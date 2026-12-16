"""Improved single-GPU LoRA + GRPO training and deterministic inference.

Same fixed prompt and parser as the starter kit (reward.py is unchanged).
Changes vs baseline.py:
  * 128-token completions in training and inference (rules allow <=128).
  * LoRA under the 1M cap on more modules (default r=7 on q,k,v,o = 946,176).
  * 8 completions per prompt, more steps, covering all 1,800 train prompts.
  * Higher LR (5e-5) with warmup + cosine decay.
  * Optional answer-only SFT warm start on train.csv (off by default; report separately).
  * Periodic adapter checkpoints, a wall-clock budget, and per-step reward logging.
  * Validation of each checkpoint so the best one (by validation accuracy) can be picked.

Presets: --preset t4 | a100 | auto (auto reads the GPU name).
"""
import argparse, csv, json, math, os, random, time
from pathlib import Path
from reward import messages, parse_answer, arithmetic_reward, INVALID

KIT_VERSION = 6
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'

# Fixed prompt templates (same text for every question; never uses the id or difficulty).
# 'starter' is reward.messages unchanged. 'steps' asks for one short line per operation and
# shows one worked example taken from train.csv (train_0033), written by hand.
STEPS_PROMPT = (
    'Calculate {expr}. Use standard order of operations. Work step by step, one short line per '
    'operation, and split a multiplication by a two-digit number into tens and ones. '
    'End with a separate line FINAL: followed by the integer answer.\n'
    'Example for 43 * 73 - 39:\n'
    '43 * 73 = 43 * 70 + 43 * 3 = 3010 + 129 = 3139\n'
    '3139 - 39 = 3100\n'
    'FINAL: 3100')
# 'fewshot': the same instruction for every question, preceded by two fixed worked examples as earlier
# chat turns. Both are train.csv questions (train_0033, train_0026), worked by hand. The two-digit
# multiplication is split into tens and ones, one operation per line.
FEWSHOT_USER = ('Calculate {expr}. Use standard order of operations. Show each step on its own line. '
                'End with a separate line FINAL: followed by the integer answer.')
FEWSHOT = [
    ('43 * 73 - 39', '43 * 73 = 43 * 70 + 43 * 3\n43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n'
                     '3139 - 39 = 3100\nFINAL: 3100'),
    ('(45 - 13) * 7', '45 - 13 = 32\n32 * 7 = 224\nFINAL: 224'),
]
# 'split': a fixed system rule + four fixed worked train examples (train_0005, train_0055, train_0026,
# train_0001) as earlier chat turns. Three of them show the same split for a two-digit multiplier:
# a * b = a * (tens) + a * (ones), each part a two-digit-by-one-digit product (which the model already
# gets right ~100% of the time), then one addition and one subtraction.
SPLIT_SYSTEM = ('You are a careful arithmetic assistant. Never multiply two two-digit numbers in one step. '
                'Split the second number into tens and ones: a * b = a * (tens) + a * (ones). '
                'Write one operation per line. The last line is FINAL: followed by the integer answer.')
SPLIT_SHOTS = [
    ('76 * 92 - 36', '76 * 92 = 76 * 90 + 76 * 2\n76 * 9 = 684, so 76 * 90 = 6840\n76 * 2 = 152\n'
                     '6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'),
    ('(45 - 13) * 7', '45 - 13 = 32\n32 * 7 = 224\nFINAL: 224'),
    ('26 * 86 - 32', '26 * 86 = 26 * 80 + 26 * 6\n26 * 8 = 208, so 26 * 80 = 2080\n26 * 6 = 156\n'
                     '2080 + 156 = 2236\n2236 - 32 = 2204\nFINAL: 2204'),
    ('54 + 5 * 9', '5 * 9 = 45\n54 + 45 = 99\nFINAL: 99'),
]
# 'split2': like 'split', but each two-digit multiplication starts by splitting the multiplier
# ('92 = 90 + 2'), so the answer never begins with 'a * b =' (where the model jumps to a product).
SPLIT2_SYSTEM = ('You are a careful arithmetic assistant. To multiply two two-digit numbers a * b, '
                 'first write b as tens + ones, then multiply a by each part, then add. '
                 'Write one operation per line. The last line is FINAL: followed by the integer answer.')
SPLIT2_SHOTS = [
    ('76 * 92 - 36', '92 = 90 + 2\n76 * 9 = 684, so 76 * 90 = 6840\n76 * 2 = 152\n'
                     '6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'),
    ('(45 - 13) * 7', '45 - 13 = 32\n32 * 7 = 224\nFINAL: 224'),
    ('26 * 86 - 32', '86 = 80 + 6\n26 * 8 = 208, so 26 * 80 = 2080\n26 * 6 = 156\n'
                     '2080 + 156 = 2236\n2236 - 32 = 2204\nFINAL: 2204'),
    ('54 + 5 * 9', '5 * 9 = 45\n54 + 45 = 99\nFINAL: 99'),
    ('43 * 73 - 39', '73 = 70 + 3\n43 * 7 = 301, so 43 * 70 = 3010\n43 * 3 = 129\n'
                     '3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100'),
]
PROMPT = 'starter'


def msgs(expression):
    if PROMPT in ('split', 'split2'):
        system, shots = (SPLIT_SYSTEM, SPLIT_SHOTS) if PROMPT == 'split' else (SPLIT2_SYSTEM, SPLIT2_SHOTS)
        out = [{'role': 'system', 'content': system}]
        for q, a in shots:
            out += [{'role': 'user', 'content': FEWSHOT_USER.format(expr=q)}, {'role': 'assistant', 'content': a}]
        return out + [{'role': 'user', 'content': FEWSHOT_USER.format(expr=expression)}]
    if PROMPT == 'starter':
        return messages(expression)
    if PROMPT == 'steps':
        return [{'role': 'user', 'content': STEPS_PROMPT.format(expr=expression)}]
    out = []
    for q, a in FEWSHOT:
        out += [{'role': 'user', 'content': FEWSHOT_USER.format(expr=q)}, {'role': 'assistant', 'content': a}]
    return out + [{'role': 'user', 'content': FEWSHOT_USER.format(expr=expression)}]


def template(expr):
    """Question shape from its text, e.g. 'NN * NN - NN' -> 'mulsub'. Used only to reweight training data."""
    import re
    shape = re.sub(r'\d+', 'N', expr.replace(' ', ''))
    return {'N+N': 'add', 'N-N': 'sub', 'N*N': 'mul', 'N+N*N': 'addmul',
            '(N-N)*N': 'submul', 'N*N-N': 'mulsub'}.get(shape, 'other')
CAP = 1_000_000

# Run sizes. One optimizer step = PROMPTS_PER_STEP prompts x NUM_GEN completions.
# Step-time numbers are rough guesses, not measurements; the notebook prints real ones.
PRESETS = {
    #       prompts/step  microbatch  steps   (prompts seen)       guessed time
    't4':   dict(prompts_per_step=4, micro_bs=16, steps=450),   # 1,800 = 1 epoch, ~2.5-3.5 h
    'a100': dict(prompts_per_step=8, micro_bs=32, steps=450),   # 3,600 = 2 epochs, ~1.5-2.5 h
}


def pick_preset(name):
    if name != 'auto':
        return name
    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else ''
    return 'a100' if any(k in gpu for k in ('A100', 'H100', 'L4', 'A10', 'L40')) else 't4'


def load_base(model_name=MODEL):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cpu = os.environ.get('ALLOW_CPU') == '1' and not torch.cuda.is_available()
    if not torch.cuda.is_available() and not cpu:
        raise RuntimeError('Select a GPU runtime.')
    bf16 = (not cpu) and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.float32 if cpu else (torch.bfloat16 if bf16 else torch.float16)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, attn_implementation='sdpa')
    model = model.to('cpu' if cpu else 'cuda')
    return model, tok, bf16, cpu


def read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- SFT warm start
def sft_warm_start(model, tok, rows, a, use_fp16, device):
    """Answer-only SFT on train.csv: target is exactly 'FINAL: <answer>'.
    Allowed by the rules as a warm start; GRPO still runs afterwards and must be reported separately."""
    import torch
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.sft_lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda', enabled=use_fp16)
    eos = tok.eos_token or '<|im_end|>'
    examples = []
    for r in rows:
        prompt = tok.apply_chat_template(msgs(r['expression']), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)['input_ids']
        c_ids = tok(f"FINAL: {int(r['answer'])}{eos}", add_special_tokens=False)['input_ids']
        examples.append((p_ids, c_ids))
    rng = random.Random(a.seed)
    log = []
    total = a.sft_epochs * math.ceil(len(examples) / a.sft_bs)
    step = 0
    for ep in range(a.sft_epochs):
        rng.shuffle(examples)
        for i in range(0, len(examples), a.sft_bs):
            batch = examples[i:i + a.sft_bs]
            L = max(len(p) + len(c) for p, c in batch)
            ids, labels, att = [], [], []
            for p, c in batch:  # right padding for training
                pad = L - len(p) - len(c)
                ids.append(p + c + [tok.pad_token_id] * pad)
                labels.append([-100] * len(p) + c + [-100] * pad)
                att.append([1] * (len(p) + len(c)) + [0] * pad)
            ids, labels, att = (torch.tensor(x, device=device) for x in (ids, labels, att))
            for g in opt.param_groups:  # linear decay
                g['lr'] = a.sft_lr * (1 - step / total)
            with torch.autocast(device_type='cuda', dtype=torch.float16 if use_fp16 else torch.bfloat16,
                                enabled=(device == 'cuda')):
                loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if step % 10 == 0 or step == total:
                print(f'SFT step {step}/{total} loss {loss.item():.4f}', flush=True)
                log.append({'sft_step': step, 'loss': loss.item()})
    return log


# ---------------------------------------------------------------- rewards
def make_reward(kind, bonus):
    """'plain' = the starter reward (1.0 correct, 0.1 valid but wrong, 0 invalid).
    'working' = plain + `bonus` when the answer is correct AND at least one line of working
    (a non-empty line containing a digit) comes before the FINAL line. This only rewards showing
    work; it never checks the working with a calculator. Training-time only; inference is unchanged."""
    if kind == 'plain':
        return arithmetic_reward
    import re
    if kind == 'decomp':
        # Structural check only (no arithmetic): the working multiplies by a round ten, e.g. '43 * 70'.
        tens = re.compile(r'\d+\s*\*\s*[1-9]0\b')
        def decomp_reward(completions, answer, expression, **kw):
            texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
            base = arithmetic_reward(completions, answer)
            return [r + bonus if (r == 1.0 and template(e) == 'mulsub' and tens.search(t)) else r
                    for t, r, e in zip(texts, base, expression)]
        decomp_reward.__name__ = 'decomp_reward'
        return decomp_reward
    if kind == 'strict':
        # For 'NN * NN - NN' only: a correct answer that skips the split earns 1.0 - bonus,
        # so the split form always wins inside a group. Structural check only, no arithmetic.
        tens = re.compile(r'\d+\s*\*\s*[1-9]0\b')
        def strict_reward(completions, answer, expression, **kw):
            texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
            base = arithmetic_reward(completions, answer)
            return [r - bonus if (r == 1.0 and template(e) == 'mulsub' and not tens.search(t)) else r
                    for t, r, e in zip(texts, base, expression)]
        strict_reward.__name__ = 'strict_reward'
        return strict_reward
    def working_reward(completions, answer, **kw):
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
        base = arithmetic_reward(completions, answer, **kw)
        out = []
        for t, r in zip(texts, base):
            lines = [l for l in t.strip().splitlines() if l.strip()]
            shows_work = len(lines) >= 2 and any(re.search(r'[0-9]', l) for l in lines[:-1])
            out.append(r + bonus if (r == 1.0 and shows_work) else r)
        return out
    working_reward.__name__ = 'working_reward'
    return working_reward


def weighted_rows(rows, weights, seed):
    """Repeat rows by template or difficulty, e.g. 'easy=0.3,medium=0.5,submul=1,mulsub=4'.
    A template key (add, sub, mul, addmul, submul, mulsub) wins over a difficulty key. Fractions sample a subset."""
    w = {k: float(v) for k, v in (x.split('=') for x in weights.split(','))} if weights else {}
    rng = random.Random(seed); out = []
    for r in rows:
        k = w.get(template(r['expression']), w.get(r['difficulty'], 1.0))
        n = int(k) + (1 if rng.random() < k - int(k) else 0)
        out += [r] * n
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- GRPO training
def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model, tok, bf16, cpu = load_base(a.model)
    preset = pick_preset(a.preset)
    P = dict(PRESETS[preset])
    for k in ('prompts_per_step', 'micro_bs', 'steps'):
        if getattr(a, k) is not None: P[k] = getattr(a, k)
    completions_per_step = P['prompts_per_step'] * a.num_gen
    micro = min(P['micro_bs'], completions_per_step)
    assert completions_per_step % micro == 0, 'completions per step must be a multiple of micro_bs'
    grad_accum = completions_per_step // micro

    targets = a.targets.split(',')
    alpha = a.alpha if a.alpha else 2 * a.rank
    if a.init_adapter:  # continue training an earlier adapter (its rank/targets are kept)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
        print('Continuing from adapter', a.init_adapter)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=alpha,
                                                 target_modules=targets, lora_dropout=0.0, bias='none'))
    for p in model.parameters():  # FP32 adapters for stable FP16 scaling
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}  (cap {CAP:,})'); assert 0 < n <= CAP

    rows = read_rows(a.data)
    a.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if not cpu: torch.cuda.reset_peak_memory_stats()

    sft_log, sft_seconds = [], 0.0
    if a.sft_epochs > 0:
        sft_log = sft_warm_start(model, tok, rows, a, use_fp16=(not bf16 and not cpu), device='cpu' if cpu else 'cuda')
        sft_seconds = time.monotonic() - start
        model.save_pretrained(str(a.output / 'sft_adapter')); tok.save_pretrained(str(a.output / 'sft_adapter'))
        (a.output / 'sft_history.json').write_text(json.dumps(sft_log, indent=2))
        print(f'SFT warm start done in {sft_seconds/60:.1f} min; adapter saved to {a.output/"sft_adapter"}')

    grpo_rows = weighted_rows(rows, a.weights, a.seed)
    if a.epochs:
        P['steps'] = math.ceil(a.epochs * len(grpo_rows) / P['prompts_per_step'])
    ds = Dataset.from_list([{'prompt': msgs(r['expression']), 'answer': int(r['answer']),
                             'expression': r['expression']} for r in grpo_rows])
    from collections import Counter
    print('GRPO prompt mix:', dict(Counter(template(r['expression']) for r in grpo_rows)), f'reward={a.reward}')
    print(f'Preset {preset}: {P["prompts_per_step"]} prompts x {a.num_gen} completions per step, '
          f'microbatch {micro}, grad_accum {grad_accum}, {P["steps"]} steps '
          f'({P["steps"]*P["prompts_per_step"]/len(grpo_rows):.2f} passes over {len(grpo_rows)} weighted prompts)')

    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=P['steps'],
        per_device_train_batch_size=micro, gradient_accumulation_steps=grad_accum,
        num_generations=a.num_gen, max_prompt_length=1024, max_completion_length=a.max_new_tokens,
        learning_rate=a.lr, lr_scheduler_type='cosine', warmup_ratio=0.03, max_grad_norm=1.0,
        temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta, loss_type=a.loss_type,
        mask_truncated_completions=a.mask_truncated,
        num_iterations=1, fp16=(not bf16 and not cpu), bf16=bf16,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False, logging_steps=a.log_every, save_strategy='no', report_to='none',
        remove_unused_columns=False, seed=a.seed, use_cpu=cpu, log_completions=False)

    out = a.output
    class Budget(TrainerCallback):
        """Save adapter checkpoints every save_every steps; stop cleanly at the time budget."""
        def on_step_end(self, args, state, control, **kw):
            s = state.global_step
            if a.save_every and s % a.save_every == 0 and s < P['steps']:
                d = out / 'checkpoints' / f'step{s:04d}'
                model.save_pretrained(str(d)); tok.save_pretrained(str(d))
                (out / 'history.json').write_text(json.dumps(state.log_history, indent=2))
            if s == 3:
                per = (time.monotonic() - start - sft_seconds) / 3
                print(f'\n~{per:.1f}s/step so far -> full run ~{per*P["steps"]/3600:.2f} h '
                      f'(first steps are slower; budget {a.budget_min} min)', flush=True)
            el = time.monotonic() - start
            (out / 'progress.txt').write_text(f'step {s}/{P["steps"]}  elapsed {el/60:.1f} min  '
                                             f'~{el/max(s,1):.1f} s/step\n')
            if a.budget_min and time.monotonic() - start > a.budget_min * 60:
                print(f'\nTime budget reached at step {s}; stopping and saving.', flush=True)
                control.should_training_stop = True

    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                          reward_funcs=make_reward(a.reward, a.work_bonus), train_dataset=ds, callbacks=[Budget()])
    trainer.train()
    trainer.save_model(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    (out / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'preset': preset, 'trainable_parameters': n, 'rank': a.rank, 'alpha': alpha, 'targets': targets,
             'lr': a.lr, 'beta': a.beta, 'num_generations': a.num_gen, 'prompts_per_step': P['prompts_per_step'],
             'max_completion_length': a.max_new_tokens, 'temperature': a.temperature, 'loss_type': a.loss_type,
             'planned_steps': P['steps'], 'completed_steps': trainer.state.global_step,
             'sft_epochs': a.sft_epochs, 'weights': a.weights, 'reward': a.reward, 'work_bonus': a.work_bonus,
             'mask_truncated': a.mask_truncated, 'prompt': a.prompt,
             'init_adapter': str(a.init_adapter) if a.init_adapter else None, 'num_gen_arg': a.num_gen, 'epochs_arg': a.epochs, 'sft_seconds': sft_seconds,
             'seconds_total': time.monotonic() - start,
             'peak_allocated_gib': None if cpu else torch.cuda.max_memory_allocated() / 2**30,
             'gpu': 'cpu' if cpu else torch.cuda.get_device_name(), 'seed': a.seed}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)


# ---------------------------------------------------------------- inference
def generate(model, tok, rows, batch, device, max_new_tokens=128):
    import torch
    preds, traces = [], []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        prompts = [tok.apply_chat_template(msgs(r['expression']), tokenize=False, add_generation_prompt=True) for r in b]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_token_type_ids=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(b, texts):
            p = parse_answer(t)
            preds.append({'id': r['id'], 'answer': p})
            traces.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                           'gold': r.get('answer'), 'completion': t, 'prediction': p})
    return preds, traces


def score(rows, preds):
    res = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
        if pairs:
            res[level] = sum(int(r['answer']) == p['answer'] for r, p in pairs) / len(pairs)
    res['invalid'] = sum(p['answer'] == INVALID for p in preds) / max(1, len(preds))
    return res


def predict(a):
    """Evaluate one or more adapters (or the base model with --adapter none) on a CSV."""
    from peft import PeftModel
    base, tok, _, cpu = load_base(a.model)
    device = 'cpu' if cpu else 'cuda'
    rows = read_rows(a.data)
    if a.limit: rows = rows[:a.limit]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model = base if not a.adapter else PeftModel.from_pretrained(base, str(a.adapter))
    model.eval(); model.config.use_cache = True
    t0 = time.monotonic()
    preds, traces = generate(model, tok, rows, a.batch, device, a.max_new_tokens)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    print(f'Saved {len(preds)} predictions to {a.output} in {time.monotonic()-t0:.0f}s')
    if rows and 'answer' in rows[0]:
        s = score(rows, preds)
        print('  '.join(f'{k}: {v:.2%}' for k, v in s.items()))
        a.output.with_suffix('.score.json').write_text(json.dumps(s, indent=2))
    else:  # submission sanity check
        assert len(preds) == len(rows) and all(isinstance(p['answer'], int) for p in preds)
        print(f'Invalid (sentinel) answers: {sum(p["answer"] == INVALID for p in preds)}/{len(preds)}')


def select(a):
    """Score every checkpoint (and the final adapter) on validation; write the best path to best.txt."""
    from peft import PeftModel
    base, tok, _, cpu = load_base(a.model)
    device = 'cpu' if cpu else 'cuda'
    rows = read_rows(a.data)
    if a.limit: rows = rows[:a.limit]
    run = a.run
    cands = sorted((run / 'checkpoints').glob('step*')) + [run / 'adapter']
    cands = [c for c in cands if (c / 'adapter_config.json').exists()]
    results = {}
    model = None
    for c in cands:
        if model is None:
            model = PeftModel.from_pretrained(base, str(c), adapter_name='cur')
        else:
            model.delete_adapter('cur'); model.load_adapter(str(c), adapter_name='cur')
        model.set_adapter('cur'); model.eval()
        preds, _ = generate(model, tok, rows, a.batch, device, a.max_new_tokens)
        results[str(c)] = score(rows, preds)
        print(c.name, '  '.join(f'{k}: {v:.2%}' for k, v in results[str(c)].items()), flush=True)
    order = list(results)  # ties go to the later checkpoint
    best = max(order, key=lambda k: (results[k]['all'], order.index(k)))
    (run / 'selection.json').write_text(json.dumps(results, indent=2))
    (run / 'best.txt').write_text(best)
    print(f'Best on {a.data}: {best} ({results[best]["all"]:.2%})')


def probe(a):
    """Quick prompt check on validation 'NN * NN - NN' rows: greedy accuracy, how often the greedy answer
    uses the tens/ones split, and how often sampled answers (temperature 1.0) use it. No training."""
    import re, torch
    from peft import PeftModel
    base, tok, _, cpu = load_base(a.model)
    device = 'cpu' if cpu else 'cuda'
    model = base if not a.adapter else PeftModel.from_pretrained(base, str(a.adapter))
    model.eval()
    rows = [r for r in read_rows(a.data) if template(r['expression']) == 'mulsub']
    if a.limit: rows = rows[:a.limit]
    tens = re.compile(r'\d+\s*\*\s*[1-9]0\b')
    preds, traces = generate(model, tok, rows, a.batch, device, a.max_new_tokens)
    acc = sum(int(r['answer']) == p['answer'] for r, p in zip(rows, preds)) / len(rows)
    split = sum(bool(tens.search(t['completion'])) for t in traces) / len(rows)
    sampled_split, sampled_acc, n = 0, 0, 0
    for r in rows[:a.sample_rows]:
        text = tok.apply_chat_template(msgs(r['expression']), tokenize=False, add_generation_prompt=True)
        inp = tok([text] * a.samples, add_special_tokens=False, return_token_type_ids=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            ids = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=1.0,
                                 top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
        for t in tok.batch_decode(ids[:, inp['input_ids'].shape[1]:], skip_special_tokens=True):
            n += 1; sampled_split += bool(tens.search(t)); sampled_acc += parse_answer(t) == int(r['answer'])
    res = {'prompt': PROMPT, 'adapter': str(a.adapter) if a.adapter else None, 'rows': len(rows),
           'greedy_acc': acc, 'greedy_split_rate': split,
           'sampled_split_rate': sampled_split / max(n, 1), 'sampled_acc': sampled_acc / max(n, 1)}
    print(json.dumps(res, indent=1))
    for t in traces[:3]:
        print(t['expression'], '| gold', t['gold']); print(t['completion']); print('---')
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    for s in ('train', 'predict', 'select', 'probe'):
        q = sub.add_parser(s)
        q.add_argument('--model', default=MODEL)
        q.add_argument('--max-new-tokens', dest='max_new_tokens', type=int, default=128)
        q.add_argument('--batch', type=int, default=32)
        q.add_argument('--limit', type=int, default=0)
    t = sub.choices['train']
    t.add_argument('--data', type=Path, default=Path('train.csv'))
    t.add_argument('--output', type=Path, default=Path('run'))
    t.add_argument('--preset', default='auto', choices=['auto', 't4', 'a100'])
    t.add_argument('--steps', type=int); t.add_argument('--prompts-per-step', dest='prompts_per_step', type=int)
    t.add_argument('--micro-bs', dest='micro_bs', type=int)
    t.add_argument('--num-gen', dest='num_gen', type=int, default=8)
    t.add_argument('--rank', type=int, default=7); t.add_argument('--alpha', type=int, default=0)
    t.add_argument('--targets', default='q_proj,k_proj,v_proj,o_proj')
    t.add_argument('--lr', type=float, default=5e-5); t.add_argument('--beta', type=float, default=0.02)
    t.add_argument('--temperature', type=float, default=0.9)
    t.add_argument('--epochs', type=float, default=0, help='if set, overrides --steps: passes over the weighted prompt set')
    t.add_argument('--weights', default='', help="difficulty repeat weights, e.g. 'easy=1,medium=2,hard=2'")
    t.add_argument('--reward', default='plain', choices=['plain', 'working', 'decomp', 'strict'])
    t.add_argument('--init-adapter', dest='init_adapter', type=Path)
    t.add_argument('--work-bonus', dest='work_bonus', type=float, default=0.2)
    t.add_argument('--mask-truncated', dest='mask_truncated', action='store_true')
    t.add_argument('--loss-type', dest='loss_type', default='grpo', choices=['grpo', 'bnpo', 'dr_grpo'])
    t.add_argument('--sft-epochs', dest='sft_epochs', type=int, default=0)
    t.add_argument('--sft-lr', dest='sft_lr', type=float, default=1e-4)
    t.add_argument('--sft-bs', dest='sft_bs', type=int, default=16)
    t.add_argument('--save-every', dest='save_every', type=int, default=50)
    t.add_argument('--log-every', dest='log_every', type=int, default=5)
    t.add_argument('--budget-min', dest='budget_min', type=float, default=0)
    t.add_argument('--seed', type=int, default=42)
    e = sub.choices['predict']
    e.add_argument('--data', type=Path, default=Path('validation.csv'))
    e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, default=Path('predictions.csv'))
    sl = sub.choices['select']
    sl.add_argument('--run', type=Path, default=Path('run'))
    sl.add_argument('--data', type=Path, default=Path('validation.csv'))
    for q in sub.choices.values():
        q.add_argument('--prompt', default='starter', choices=['starter', 'steps', 'fewshot', 'split', 'split2'])
    pr = sub.choices['probe']
    pr.add_argument('--data', type=Path, default=Path('validation.csv'))
    pr.add_argument('--adapter', type=Path); pr.add_argument('--output', type=Path)
    pr.add_argument('--samples', type=int, default=8); pr.add_argument('--sample-rows', dest='sample_rows', type=int, default=24)
    a = p.parse_args()
    PROMPT = a.prompt
    {'train': train, 'predict': predict, 'select': select, 'probe': probe}[a.mode](a)
