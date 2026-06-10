from pathlib import Path
import re

p = Path("train_sdmL1.py")
s = p.read_text()

# 1) ensure global numpy import
if "import numpy as np" not in s:
    s = "import numpy as np\n" + s

# 2) remove any local "import torch, numpy as np" (keep torch only)
s = s.replace("import torch, numpy as np", "import torch")

# 3) find the test() function body
m_test = re.search(r"\ndef\s+test\s*\(.*?\):", s)
if not m_test:
    raise SystemExit("Couldn't find def test(...) in train_sdmL1.py")
start = m_test.end()  # start of test body (after 'def test(...)')
# find end of test: next def or end of file
m_next = re.search(r"\ndef\s+\w+\s*\(", s[start:])
end = start + (m_next.start() if m_next else len(s[start:]))

body = s[start:end]

# 4) find where metrics start: first 'dice = dc(' inside test()
m_dice = re.search(r"\n([ \t]*)dice\s*=\s*dc\(", body)
if not m_dice:
    raise SystemExit("Couldn't find 'dice = dc(' inside test()")
indent = m_dice.group(1)  # leading spaces used in test loop

# 5) find where the per-case prints/summary begin, anchor by 'print(f"Test Case'
m_print = re.search(r'\n[ \t]*print\(\s*f["\']Test Case', body)
if not m_print:
    # fallback: anchor to 'import numpy as np' that appears before summary in your file
    m_print = re.search(r'\n[ \t]*import numpy as np', body)
    if not m_print:
        raise SystemExit("Couldn't find summary print anchor in test()")

metrics_start = m_dice.start()
metrics_end = m_print.start()

# 6) build the clean, single metrics block with correct indentation
IND = indent
IND2 = IND + "    "  # one level deeper

block = (
    f"\n{IND}# --- shape guard: upsample pred to GT size if needed ---\n"
    f"{IND}if pred_bin.shape != gt_bin.shape:\n"
    f"{IND2}import torch\n"
    f"{IND2}import torch.nn.functional as F\n"
    f"{IND2}_t = torch.from_numpy(pred_bin.astype(np.float32))[None, None].cuda()\n"
    f"{IND2}_t = F.interpolate(_t, size=list(gt_bin.shape), mode=\"nearest\", align_corners=False)\n"
    f"{IND2}pred_bin = (_t[0,0].detach().cpu().numpy() > 0.5).astype(np.uint8)\n"
    f"\n{IND}# now safe to compute metrics\n"
    f"{IND}dice = dc(pred_bin, gt_bin)\n"
    f"{IND}jaccard = jc(pred_bin, gt_bin)\n"
    f"{IND}if pred_bin.any() and gt_bin.any():\n"
    f"{IND2}hd_distance = hd95(pred_bin, gt_bin)\n"
    f"{IND}else:\n"
    f"{IND2}hd_distance = float(\"nan\")\n"
    f"{IND2}print(\"Skip HD computation: prediction or ground truth is empty.\")\n"
)

# 7) replace anything between the first 'dice = dc(' and the summary anchor with our clean block
body_fixed = body[:metrics_start] + block + body[metrics_end:]

s_fixed = s[:start] + body_fixed + s[end:]
p.write_text(s_fixed)
print("✅ Patched metrics block in train_sdmL1.py")
