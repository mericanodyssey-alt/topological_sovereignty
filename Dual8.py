import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import csv

# =========================
# 1. Constants (The Extinction Regime)
# =========================
HIDDEN_SIZE = 8        # Starvation level
SEQ_LEN = 20           
TASK_B_LEN = 24        
MAX_TRAIN_STEPS = 250000 
ACC_THRESHOLD = 0.70   
PRE_STEPS = 5
POST_STEPS = 100       
ETA = 5.0              
NUM_SEEDS = 50
device = torch.device("cpu")

# =========================
# 2. Model & Logic
# =========================
full_vocab = "0123456789+-=()[]"
char_to_id = {c: i for i, c in enumerate(full_vocab)}

class SharedGRU(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.embed = nn.Embedding(len(full_vocab), 8)
        self.gru = nn.GRU(8, hidden_size, batch_first=True)
        self.task_a_head = nn.Linear(hidden_size, len(full_vocab)) 
        self.task_b_head = nn.Linear(hidden_size, 2)

    def forward(self, x, h=None):
        e = self.embed(x)
        out, h_new = self.gru(e, h)
        return self.task_a_head(out), self.task_b_head(h_new.squeeze(0)), h_new

def gen_task_a():
    val = random.randint(1, 3)
    s = f"{val}"
    for _ in range(2):
        op = random.choice(["+", "-"])
        digit = random.randint(0, 2)
        if op == "+": val += digit
        else: val -= digit
        s += f"{op}{digit}"
    s += f"={max(0, val)}"
    s = s.ljust(SEQ_LEN, '0')[:SEQ_LEN]
    return torch.tensor([char_to_id[c] for c in s]).to(device)

def is_nested(s):
    stack = []
    mapping = {")": "(", "]": "["}
    for char in s:
        if char in "([": stack.append(char)
        elif char in ")]":
            if not stack or stack.pop() != mapping[char]: return 0
    return 1 if not stack else 0

def gen_task_b():
    s = ""
    for _ in range(TASK_B_LEN // 2):
        pair = random.choice(["()", "[]"])
        pos = random.randint(0, len(s))
        s = s[:pos] + pair[0] + s[pos:] + pair[1]
    if random.random() > 0.5:
        idx = random.randint(0, len(s)-1)
        s = list(s); s[idx] = random.choice("()[]"); s = "".join(s)
    label = is_nested(s)
    return torch.tensor([char_to_id[c] for c in s]).to(device), torch.tensor(label).to(device)

def verify_competence(model):
    model.eval()
    a_correct, b_correct = 0, 0
    with torch.no_grad():
        for _ in range(100):
            seq_a = gen_task_a()
            logits_a, _, _ = model(seq_a[:-1].unsqueeze(0))
            if (logits_a.argmax(-1) == seq_a[1:]).float().mean() > 0.80: a_correct += 1
            seq_b, label_b = gen_task_b()
            _, logit_b, _ = model(seq_b.unsqueeze(0))
            if logit_b.argmax(-1) == label_b: b_correct += 1
    return (a_correct / 100.0), (b_correct / 100.0)

# =========================
# 3. Branching Logic (Fixes Applied)
# =========================
def run_branch(model_state, attractor_val, mode, h_start_val):
    model = SharedGRU().to(device)
    model.load_state_dict(model_state)
    lr = 0.0001 if mode == "AR" else 0.001
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    h = h_start_val.detach().clone().to(device)
    if mode in ["AR", "DC"]:
        v = h - attractor_val
        h = h + ETA * (v / (v.norm() + 1e-8))
    
    h_history = []
    grad_norms = []
    for _ in range(POST_STEPS):
        seq = gen_task_a()
        logits_a, _, h_out = model(seq[:-1].unsqueeze(0), h.unsqueeze(0).unsqueeze(0))
        h = h_out.squeeze(0).squeeze(0)
        loss = criterion(logits_a.squeeze(0), seq[1:])
        
        optimizer.zero_grad()
        loss.backward()
        
        # FIX: Measure RAW norm without clipping to see the 'Blood Pressure'
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        grad_norms.append(total_norm ** 0.5)
        
        optimizer.step()
        h = h.detach().contiguous()
        h_history.append(h.clone())
        
    return model, h_history, np.mean(grad_norms)

def probe_b_no_reset(m, h_state):
    m.eval()
    c = 0
    with torch.no_grad():
        for _ in range(100):
            s, l = gen_task_b()
            # TRUE SCAR CARRY: starts from the end of the denial window
            _, logit, _ = m(s.unsqueeze(0), h_state.detach().unsqueeze(0).unsqueeze(0))
            if logit.argmax(-1) == l: c += 1
    return c / 100.0

# =========================
# 4. Main Execution
# =========================
results_log = []
seeds_failed_to_converge = 0

try:
    for seed in range(NUM_SEEDS):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        model = SharedGRU().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        win_b = []
        
        stable_model = None
        print(f"Seed {seed} | Training...")
        for step in range(MAX_TRAIN_STEPS):
            model.train()
            if random.random() > 0.5:
                seq = gen_task_a(); logits_a, _, _ = model(seq[:-1].unsqueeze(0))
                loss = criterion(logits_a.squeeze(0), seq[1:])
            else:
                seq, label = gen_task_b(); _, logit_b, _ = model(seq.unsqueeze(0))
                loss = criterion(logit_b, label.unsqueeze(0))
                win_b.append((logit_b.argmax(-1) == label).float().item())
            
            optimizer.zero_grad(); loss.backward(); optimizer.step()

            if step % 10000 == 0 and step > 0:
                acc_b = np.mean(win_b[-400:]) if len(win_b) > 400 else 0
                if acc_b > ACC_THRESHOLD:
                    v_a, v_b = verify_competence(model)
                    if v_a > 0.70 and v_b > 0.70:
                        stable_model = model; break
        
        if stable_model is None:
            seeds_failed_to_converge += 1
            print(f"  [SKIPPED] Seed {seed} failed to reach competence.")
            continue

        # Build reference and attractor
        hs_ref = []
        h = torch.zeros(HIDDEN_SIZE).to(device)
        stable_model.eval() 
        with torch.no_grad():
            for _ in range(PRE_STEPS + POST_STEPS):
                seq = gen_task_a()
                _, _, h_out = stable_model(seq[:-1].unsqueeze(0), h.unsqueeze(0).unsqueeze(0))
                h = h_out.squeeze(0).squeeze(0)
                hs_ref.append(h.detach().clone())
        
        attractor_val = torch.stack(hs_ref[:PRE_STEPS]).mean(dim=0).detach()
        h_at_rupture_val = hs_ref[PRE_STEPS-1].detach()
        
        # Branching
        m_ar, h_ar, g_ar = run_branch(stable_model.state_dict(), attractor_val, "AR", h_at_rupture_val)
        m_dc, h_dc, g_dc = run_branch(stable_model.state_dict(), attractor_val, "DC", h_at_rupture_val)

        ref_window = hs_ref[PRE_STEPS:]
        d_ar = float(np.mean([torch.norm(ha - hr).item() for ha, hr in zip(h_ar, ref_window)]))
        d_dc = float(np.mean([torch.norm(hd - hr).item() for hd, hr in zip(h_dc, ref_window)]))

        results_log.append({
            "seed": seed, "d_ar": d_ar, "d_dc": d_dc,
            "grad_ar": g_ar, "grad_dc": g_dc,
            "acc_b_ref": probe_b_no_reset(stable_model, hs_ref[-1]),
            "acc_b_ar": probe_b_no_reset(m_ar, h_ar[-1]),
            "acc_b_dc": probe_b_no_reset(m_dc, h_dc[-1])
        })
        print(f"  [DONE] Seed {seed} | Grad Gap: {g_dc - g_ar:.4f}")

except KeyboardInterrupt:
    print("\nInterrupted.")
finally:
    if results_log:
        keys = results_log[0].keys()
        with open("exp2_5_results.csv", "w", newline="") as f:
            dict_writer = csv.DictWriter(f, keys)
            dict_writer.writeheader()
            dict_writer.writerows(results_log)
        print("Results saved to exp2_5_results.csv")
    print(f"Experiment Complete. Total Failed Seeds: {seeds_failed_to_converge}/{NUM_SEEDS}")