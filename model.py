"""Train and compare spelling augmentation on the shared game-chat splits."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from augmentation import apply_spelling_rule, TRAINING_RULES, WORD_PATTERN, PROTECTED_WORDS

DATA = Path('data/processed')
OUT = Path('results')
SEED = 42
MODELS = {'distilbert': ('distilbert/distilbert-base-uncased', '12040accade4e8a0f71eabdb258fecc2e7e948be'),
          'modernbert': ('answerdotai/ModernBERT-base', '8949b909ec900327062f0ebf497f51aef5e6f0c8')}


def load(split):
    return pd.concat([pd.read_csv(DATA / f'{source}_{split}.csv', keep_default_na=False) for source in ('conda', 'league')], ignore_index=True)


def alter(frame, rule, seed=SEED, probability=1):
    rng = random.Random(seed)
    rows = frame.copy()
    attempted, changed, rules, texts = [], [], [], []
    for text in rows.text:
        attempt = rng.random() < probability
        selected = rng.choice(TRAINING_RULES) if rule == 'training' and attempt else rule
        if attempt and selected in TRAINING_RULES:
            altered = apply_spelling_rule(text, selected, rng)
        elif attempt and selected in ('spacing', 'swap'):
            candidates = [m for m in WORD_PATTERN.finditer(text) if m.group().isalpha() and len(m.group()) >= 3 and m.group().casefold() not in PROTECTED_WORDS and not (m.group() == 'SEPA' and text[m.start()-1:m.start()] == '[' and text[m.end():m.end()+1] == ']') and (selected != 'swap' or len(set(m.group().lower())) > 1)]
            if candidates:
                m = rng.choice(candidates)
                word = m.group()
                if selected == 'spacing':
                    i = rng.randrange(1, len(word))
                    word = word[:i] + ' ' + word[i:]
                else:
                    positions = [i for i in range(len(word) - 1) if word[i].lower() != word[i+1].lower()]
                    i = rng.choice(positions)
                    word = word[:i] + word[i+1] + word[i] + word[i+2:]
                altered = text[:m.start()] + word + text[m.end():]
            else:
                altered = text
        else:
            altered = text
        attempted.append(attempt)
        changed.append(altered != text)
        rules.append(selected if attempt else 'none')
        texts.append(altered)
    rows['original_text'] = rows.text
    rows['text'] = texts
    rows['attempted'] = attempted
    rows['changed'] = changed
    rows['rule'] = rules
    return rows


class Texts(Dataset):
    def __init__(self, frame, tokenizer):
        self.tokens = tokenizer(frame.text.tolist(), truncation=True, max_length=128)
        self.labels = frame.label.tolist()
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.tokens.items()}, 'labels': self.labels[i]}


def probabilities(logits):
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()


def metric(result):
    return {'macro_f1': f1_score(result.label_ids, probabilities(result.predictions) >= .5, labels=[0, 1], average='macro', zero_division=0)}


def summary(frame):
    y, p = frame.label.to_numpy(), frame.probability.to_numpy()
    pred = p >= .5
    tn, fp, _, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(rows=len(y), macro_f1=f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0),
                toxic_precision=precision_score(y, pred, zero_division=0), toxic_recall=recall_score(y, pred, zero_division=0),
                false_positive_rate=fp / (tn + fp) if tn + fp else np.nan, brier=brier_score_loss(y, p))


def train(architecture, augmented, smoke, seed=SEED, epochs=2, learning_rate=2e-5, warmup=0, run_dir=None):
    name = architecture + ('-augmented' if augmented else '-clean')
    out = Path(run_dir) if run_dir else (OUT / 'smoke' if smoke else OUT) / name
    out.mkdir(parents=True, exist_ok=True)
    train, val = load('train'), load('val')
    if smoke:
        train = train.groupby(['game', 'label'], group_keys=False).sample(n=8, random_state=seed)
        val = val.groupby(['game', 'label'], group_keys=False).sample(n=4, random_state=seed)
    if augmented:
        train = alter(train, 'training', seed=seed, probability=.5)
        train.groupby(['game', 'label', 'rule'], as_index=False).agg(rows=('text', 'size'), attempted=('attempted', 'sum'), changed=('changed', 'sum')).to_csv(out / 'augmentation_counts.csv', index=False)
        train.groupby(['game', 'label', 'rule'], group_keys=False).head(5)[['game', 'label', 'rule', 'original_text', 'text']].to_csv(out / 'augmentation_examples.csv', index=False)
    set_seed(seed)
    checkpoint, revision = MODELS[architecture]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, revision=revision, num_labels=2, id2label={0:'non_toxic', 1:'toxic'}, label2id={'non_toxic':0, 'toxic':1})
    args = TrainingArguments(output_dir=str(out / 'checkpoints'), num_train_epochs=1 if smoke else epochs,
        per_device_train_batch_size=16, per_device_eval_batch_size=16, learning_rate=learning_rate, warmup_steps=warmup, optim='adamw_torch',
        seed=seed, data_seed=seed, bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        eval_strategy='epoch', save_strategy='epoch', logging_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='macro_f1', greater_is_better=True, save_only_model=True, save_total_limit=2, report_to='none')
    trainer = Trainer(model=model, args=args, train_dataset=Texts(train, tokenizer), eval_dataset=Texts(val, tokenizer),
                      data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if torch.cuda.is_available() else None), processing_class=tokenizer, compute_metrics=metric)
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    trainer.save_model(str(out / 'best_model'))
    AutoTokenizer.from_pretrained(out / 'best_model', local_files_only=True)
    AutoModelForSequenceClassification.from_pretrained(out / 'best_model', local_files_only=True)
    val['probability'] = probabilities(trainer.predict(Texts(val, tokenizer)).predictions)
    pd.DataFrame([{'scope': scope, **summary(rows)} for scope, rows in [('overall', val), *val.groupby('game')]]).to_csv(out / 'validation_metrics.csv', index=False)
    (out / 'learning_curve.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    (out / 'run_config.json').write_text(json.dumps({'model': checkpoint, 'revision': revision, 'seed': seed, 'max_length': 128, 'batch_size': 16, 'learning_rate': learning_rate, 'warmup': warmup, 'epochs': 1 if smoke else epochs, 'selected_checkpoint': trainer.state.best_model_checkpoint, 'selection_macro_f1': trainer.state.best_metric, 'training_seconds': elapsed}, indent=2))


def saved_model_directories():
    model_dirs = sorted(path for path in OUT.glob('*/best_model') if path.is_dir())
    if not model_dirs:
        raise SystemExit(
            f'No saved models found under {OUT}/*/best_model. '
            'Restore a checkpoint using PROJECT_HANDOFF.md or run the train command first.'
        )
    return model_dirs


def evaluate(split):
    model_dirs = saved_model_directories()
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    frame = load(split)
    conditions = {'clean': frame.assign(original_text=frame.text, changed=False, rule='clean')}
    for rule in ('lookalike', 'punctuation', 'spacing', 'swap'):
        conditions[rule] = alter(frame, rule)
    outputs = []
    for model_dir in model_dirs:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        trainer = Trainer(model=model, args=TrainingArguments(output_dir=str(model_dir.parent / 'eval'), per_device_eval_batch_size=16, report_to='none'), data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if torch.cuda.is_available() else None))
        for condition, rows in conditions.items():
            start = time.perf_counter()
            prediction = trainer.predict(Texts(rows, tokenizer))
            elapsed = time.perf_counter() - start
            scored = rows.copy()
            scored['probability'] = probabilities(prediction.predictions)
            scored['model'] = model_dir.parent.name
            scored['condition'] = condition
            scored['inference_seconds'] = elapsed
            outputs.append(scored)
    scored = pd.concat(outputs, ignore_index=True)
    scored.to_csv(OUT / f'{split}_predictions.csv', index=False)
    metrics = []
    for (model, condition), rows in scored.groupby(['model', 'condition']):
        for scope, group in [('overall', rows), *rows.groupby('game')]:
            for subset, part in [('all', group), ('changed', group[group.changed])]:
                if len(part):
                    metrics.append(dict(model=model, condition=condition, scope=scope, subset=subset, coverage=group.changed.mean(), inference_seconds=rows.inference_seconds.iloc[0], **summary(part)))
    table = pd.DataFrame(metrics)
    table.to_csv(OUT / f'{split}_metrics.csv', index=False)
    keys = ['condition', 'scope', 'subset']
    values = ['macro_f1', 'toxic_precision', 'toxic_recall', 'false_positive_rate', 'brier']
    comparisons = []
    for architecture in MODELS:
        clean = table[table.model.eq(architecture + '-clean')].set_index(keys)
        augmented = table[table.model.eq(architecture + '-augmented')].set_index(keys)
        if not clean.empty and not augmented.empty:
            delta = augmented[values] - clean[values]
            delta = delta.reset_index().assign(architecture=architecture)
            comparisons.append(delta)
    if comparisons:
        pd.concat(comparisons, ignore_index=True).to_csv(OUT / f'{split}_augmentation_deltas.csv', index=False)
    errors = scored[(scored.probability.ge(.5)) != scored.label.astype(bool)]
    errors.to_csv(OUT / f'{split}_errors.csv', index=False)
    fig, ax = plt.subplots()
    for model, rows in scored[scored.condition.eq('clean')].groupby('model'):
        observed, predicted = calibration_curve(rows.label, rows.probability, n_bins=10)
        ax.plot(predicted, observed, marker='o', label=model)
    ax.plot([0, 1], [0, 1], '--', color='gray')
    ax.set(xlabel='Mean predicted probability', ylabel='Observed toxic fraction', title=f'{split} clean calibration')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f'{split}_calibration.png')


def demo(text):
    model_dirs = saved_model_directories()
    rng = random.Random(SEED)
    altered = apply_spelling_rule(text, 'lookalike', rng)
    print(f'Original: {text}\nAltered:  {altered}')
    for model_dir in model_dirs:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        inputs = tokenizer([text, altered], truncation=True, max_length=128, padding=True, return_tensors='pt')
        with torch.inference_mode():
            scores = probabilities(model(**inputs).logits)
        print(f'{model_dir.parent.name}: original={scores[0]:.3f}, altered={scores[1]:.3f}')
    print('Scores are uncertain predictions, not definitive judgments.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'evaluate', 'demo'])
    parser.add_argument('--architecture', choices=MODELS, default='distilbert')
    parser.add_argument('--augmented', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--text')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--warmup', type=float, default=0)
    parser.add_argument('--run-dir')
    args = parser.parse_args()
    if args.action == 'train':
        train(args.architecture, args.augmented, args.smoke, args.seed, args.epochs, args.learning_rate, args.warmup, args.run_dir)
    elif args.action == 'evaluate':
        evaluate(args.split)
    else:
        demo(args.text or input('Chat: '))
