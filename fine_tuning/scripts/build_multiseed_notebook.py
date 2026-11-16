import json
from pathlib import Path


OUTPUT = Path("SDP2_MLMA_Multiseed_Validation.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


cells = [
md("""# Arabic MLMA multi-seed validation

This notebook tests whether the four-encoder findings are stable across training randomness. It reuses the completed seed-42 runs and trains only seeds **43 and 44**, producing 40 new runs: four encoders × five tasks × two additional seeds.

The notebook uses the same frozen splits and hyperparameters as the completed comparison. It saves metrics and row-level predictions after every task, deletes temporary checkpoints and refreshes one recovery archive. Disconnecting Colab will not erase completed runs.

## Scientific question

Do the observed encoder rankings remain stable when weight initialization, batch order and training randomness change?

The primary outputs are mean Macro F1, standard deviation, minimum, maximum and the winning encoder frequency for every task. A single-seed winner should not be declared generally superior when its result is unstable across seeds.
"""),
code(r'''# Connect Drive and restore the existing compact workspace
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import zipfile, shutil, json, os

DRIVE_HOME = Path('/content/drive/MyDrive/SDP2_MLMA_Clean')
ROOT = Path('/content/sdp2_mlma_work')
RECOVERY_ZIP = DRIVE_HOME/'mlma_recovery_latest.zip'
FINAL_ZIP = DRIVE_HOME/'mlma_multiseed_results.zip'

if RECOVERY_ZIP.exists() and not ROOT.exists():
    with zipfile.ZipFile(RECOVERY_ZIP, 'r') as archive:
        archive.extractall('/content')
ROOT.mkdir(parents=True, exist_ok=True)

def save_recovery_bundle():
    temp = Path('/content/mlma_recovery_latest.zip')
    if temp.exists(): temp.unlink()
    excluded = {'checkpoints', '.cache', '__pycache__'}
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in ROOT.rglob('*'):
            if path.is_file() and not excluded.intersection(path.parts):
                archive.write(path, Path(ROOT.name)/path.relative_to(ROOT))
    shutil.copy2(temp, RECOVERY_ZIP)
    print('Recovery updated:', RECOVERY_ZIP)

assert (ROOT/'frozen_splits_seed42'/'split_manifest.json').exists(), 'Existing recovery bundle with frozen splits was not restored.'
print('Workspace ready:', ROOT)
'''),
code(r'''# Install the fixed environment once
%pip -q install transformers==4.46.3 datasets==3.1.0 accelerate==1.1.1 scikit-learn==1.6.1
'''),
md("""## Run controls

The default configuration performs the full validation. To divide work across sessions, shorten `MODELS_TO_RUN`, `TASKS_TO_RUN`, or `SEEDS_TO_RUN`. Completed combinations are skipped automatically.
"""),
code(r'''# Fixed experimental protocol and optional run controls
import gc, json, random, shutil
import numpy as np, pandas as pd, torch
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, set_seed

ENCODERS = {
    'MARBERTv2': 'UBC-NLP/MARBERTv2',
    'MARBERT': 'UBC-NLP/MARBERT',
    'AraBERT_Twitter': 'aubmindlab/bert-base-arabertv02-twitter',
    'CAMeLBERT_DA': 'CAMeL-Lab/bert-base-arabic-camelbert-da',
}
TASKS = {
    'directness': {'column':'directness', 'multilabel':False},
    'hostility': {'column':'sentiment', 'multilabel':True},
    'target_attribute': {'column':'target', 'multilabel':False},
    'target_group': {'column':'group', 'multilabel':False},
    'annotator_sentiment': {'column':'annotator_sentiment', 'multilabel':True},
}

MODELS_TO_RUN = list(ENCODERS)
TASKS_TO_RUN = list(TASKS)
SEEDS_TO_RUN = [43, 44]  # Seed 42 already exists and will be included during aggregation.
MAX_LENGTH = 128
SPLITS = ROOT/'frozen_splits_seed42'
OUT = ROOT/'results'/'multiseed_validation'
OUT.mkdir(parents=True, exist_ok=True)
split_names = ('train','validation','test')
frames = {task:{split:pd.read_csv(SPLITS/task/f'{split}.csv', dtype={'HITId':str}) for split in split_names} for task in TASKS}
print('Planned new runs:', len(MODELS_TO_RUN)*len(TASKS_TO_RUN)*len(SEEDS_TO_RUN))
'''),
code(r'''# Reusable preparation, threshold and evaluation functions
def sigmoid(values): return 1/(1+np.exp(-values))

def prepare_task(task, tokenizer):
    config=TASKS[task]; column=config['column']; training=frames[task]['train']
    if config['multilabel']:
        encoder=MultiLabelBinarizer().fit([str(value).split('_') for value in training[column]])
        encode=lambda series:encoder.transform([str(value).split('_') for value in series]).astype('float32').tolist()
    else:
        encoder=LabelEncoder().fit(training[column])
        encode=lambda series:encoder.transform(series).astype('int64').tolist()
    prepared={}
    for split in split_names:
        frame=frames[task][split].reset_index(drop=True)
        dataset=Dataset.from_dict({'text':frame['tweet'].astype(str).tolist(),'labels':encode(frame[column]),'row_index':list(range(len(frame)))})
        prepared[split]=dataset.map(lambda batch:tokenizer(batch['text'],truncation=True,max_length=MAX_LENGTH),batched=True,remove_columns=['text'])
    return encoder,prepared

def thresholds_from_validation(y_true,logits):
    probabilities=sigmoid(logits); selected=np.full(y_true.shape[1],.5)
    for column in range(y_true.shape[1]):
        candidates=[]
        for threshold in np.arange(.10,.91,.05):
            score=f1_score(y_true[:,column],probabilities[:,column]>=threshold,zero_division=0)
            candidates.append((score,-abs(threshold-.5),threshold))
        selected[column]=max(candidates)[2]
    return selected

def score(task,y_true,logits,thresholds=None):
    predicted=(sigmoid(logits)>=thresholds).astype(int) if TASKS[task]['multilabel'] else logits.argmax(axis=1)
    return predicted,float(f1_score(y_true,predicted,average='macro',zero_division=0)),float(f1_score(y_true,predicted,average='micro',zero_division=0))
'''),
md("""## Train seeds 43 and 44

This is the GPU-intensive cell. It can be interrupted safely after any completed task because each result is saved immediately.
"""),
code(r'''# Fine-tune every requested encoder/task/seed combination
for model_name in MODELS_TO_RUN:
    checkpoint=ENCODERS[model_name]
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=True)
    collator=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors='pt')
    for seed in SEEDS_TO_RUN:
        for task in TASKS_TO_RUN:
            run_dir=OUT/model_name/f'seed_{seed}'
            checkpoint_dir=run_dir/'checkpoints'/task
            result_path=run_dir/f'{task}_metrics.json'
            prediction_path=run_dir/f'{task}_predictions.csv'
            run_dir.mkdir(parents=True,exist_ok=True)
            if result_path.exists() and prediction_path.exists():
                print('Skipping completed:',model_name,task,seed); continue

            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); set_seed(seed)
            print('\nTRAINING',model_name,'/',task,'/ seed',seed)
            encoder,datasets=prepare_task(task,tokenizer); labels=encoder.classes_.tolist(); config=TASKS[task]
            model=AutoModelForSequenceClassification.from_pretrained(
                checkpoint,num_labels=len(labels),id2label={i:v for i,v in enumerate(labels)},label2id={v:i for i,v in enumerate(labels)},
                problem_type='multi_label_classification' if config['multilabel'] else 'single_label_classification')

            def compute_metrics(output):
                logits,y_true=output
                predicted=(sigmoid(logits)>=.5).astype(int) if config['multilabel'] else logits.argmax(axis=1)
                return {'macro_f1':f1_score(y_true,predicted,average='macro',zero_division=0),'micro_f1':f1_score(y_true,predicted,average='micro',zero_division=0)}

            arguments=TrainingArguments(
                output_dir=str(checkpoint_dir),num_train_epochs=5,per_device_train_batch_size=16,per_device_eval_batch_size=32,
                gradient_accumulation_steps=2,learning_rate=2e-5,weight_decay=.01,warmup_ratio=.1,
                evaluation_strategy='epoch',save_strategy='epoch',logging_strategy='steps',logging_steps=25,
                load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,save_total_limit=2,
                fp16=torch.cuda.is_available(),seed=seed,data_seed=seed,report_to='none')
            trainer=Trainer(model=model,args=arguments,train_dataset=datasets['train'],eval_dataset=datasets['validation'],
                data_collator=collator,processing_class=tokenizer,compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
            trainer.train()
            validation=trainer.predict(datasets['validation'])
            selected=thresholds_from_validation(validation.label_ids,validation.predictions) if config['multilabel'] else None
            test=trainer.predict(datasets['test'])
            predicted,macro,micro=score(task,test.label_ids,test.predictions,selected)
            test_frame=frames[task]['test'][['row_uid','HITId','tweet']].reset_index(drop=True).copy()
            if config['multilabel']:
                true_values=encoder.inverse_transform(test.label_ids.astype(int)); predicted_values=encoder.inverse_transform(predicted.astype(int))
            else:
                true_values=[[v] for v in encoder.inverse_transform(test.label_ids.astype(int))]; predicted_values=[[v] for v in encoder.inverse_transform(predicted.astype(int))]
            test_frame['true']=[json.dumps(list(v),ensure_ascii=False) for v in true_values]
            test_frame['predicted']=[json.dumps(list(v),ensure_ascii=False) for v in predicted_values]
            test_frame.to_csv(prediction_path,index=False,encoding='utf-8-sig')
            row={'model':model_name,'checkpoint':checkpoint,'task':task,'seed':seed,'macro_f1':macro,'micro_f1':micro,
                 'test_rows':len(test_frame),'best_validation_macro_f1':trainer.state.best_metric,
                 'labels':labels,'thresholds':None if selected is None else dict(zip(labels,selected.tolist()))}
            result_path.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
            shutil.rmtree(checkpoint_dir,ignore_errors=True)
            save_recovery_bundle()
            del trainer,model,datasets; gc.collect(); torch.cuda.empty_cache()
print('All requested runs complete.')
'''),
md("""## Aggregate all three seeds

This cell combines the original seed-42 result with seeds 43 and 44. It reports variability and how often each encoder wins each task.
"""),
code(r'''# Combine seed 42 with new runs and quantify stability
def seed42_path(model,task):
    if model=='MARBERTv2': return ROOT/'results'/'marbertv2_five_tasks'/f'{task}_metrics.json'
    return ROOT/'results'/'arabic_transformers'/model/f'{task}_metrics.json'

rows=[]
for model in ENCODERS:
    for task in TASKS:
        original=json.loads(seed42_path(model,task).read_text(encoding='utf-8'))
        rows.append({'model':model,'task':task,'seed':42,'macro_f1':original['macro_f1'],'micro_f1':original['micro_f1']})
        for seed in (43,44):
            path=OUT/model/f'seed_{seed}'/f'{task}_metrics.json'
            if path.exists():
                value=json.loads(path.read_text(encoding='utf-8'))
                rows.append({'model':model,'task':task,'seed':seed,'macro_f1':value['macro_f1'],'micro_f1':value['micro_f1']})

seed_results=pd.DataFrame(rows)
expected=len(ENCODERS)*len(TASKS)*3
print('Available runs:',len(seed_results),'of',expected)
seed_results.to_csv(OUT/'all_seed_scores.csv',index=False,encoding='utf-8-sig')

summary=(seed_results.groupby(['task','model'])
         .agg(seeds=('seed','nunique'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std'),
              macro_f1_min=('macro_f1','min'),macro_f1_max=('macro_f1','max'),micro_f1_mean=('micro_f1','mean'))
         .reset_index())
summary.to_csv(OUT/'multiseed_summary.csv',index=False,encoding='utf-8-sig')

winners=(seed_results.loc[seed_results.groupby(['task','seed'])['macro_f1'].idxmax()]
         .groupby(['task','model']).size().rename('seed_wins').reset_index())
winners.to_csv(OUT/'encoder_wins_by_seed.csv',index=False,encoding='utf-8-sig')
display(summary.round(4)); display(winners)

import matplotlib.pyplot as plt,seaborn as sns
plt.figure(figsize=(14,6))
sns.barplot(data=seed_results,x='task',y='macro_f1',hue='model',errorbar='sd')
plt.ylim(0,1); plt.xticks(rotation=18); plt.title('Arabic MLMA: mean Macro F1 across seeds 42, 43 and 44')
plt.tight_layout(); plt.savefig(OUT/'multiseed_macro_f1.png',dpi=220,bbox_inches='tight'); plt.show()
save_recovery_bundle()
'''),
code(r'''# Export one compact multi-seed archive
temp=Path('/content/mlma_multiseed_results.zip')
if temp.exists(): temp.unlink()
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in OUT.rglob('*'):
        if path.is_file() and 'checkpoints' not in path.parts:
            archive.write(path,path.relative_to(ROOT))
shutil.copy2(temp,FINAL_ZIP)
print('Saved:',FINAL_ZIP)
'''),
md("""## Reporting rule

Report the three-seed mean and standard deviation as the primary result. Use the individual seed-42 value only when describing the historical first run. If the winning model changes across seeds or the score difference is smaller than the run-to-run variation, describe the models as statistically or practically comparable rather than declaring one universally superior.
""")
]

notebook={
    "cells":cells,
    "metadata":{"accelerator":"GPU","colab":{"name":OUTPUT.name,"provenance":[]},"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.x"}},
    "nbformat":4,"nbformat_minor":5,
}
OUTPUT.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf-8")

errors=[]
for index,cell in enumerate(cells,start=1):
    if cell['cell_type']!='code': continue
    source=''.join(cell['source'])
    checkable='\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('%','!')))
    try: compile(checkable,f'cell_{index}','exec')
    except SyntaxError as error: errors.append((index,error.lineno,error.msg))
if errors: raise RuntimeError(errors)
print(f'Created and syntax-checked {OUTPUT} with {len(cells)} cells')
