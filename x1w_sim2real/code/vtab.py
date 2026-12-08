import json, sys
for e in sys.argv[1:]:
    try:
        rs = sorted({r["step"]: r for r in map(json.loads, open(f"logs/{e}_validation.jsonl"))}.values(), key=lambda r: r["step"])
    except FileNotFoundError:
        print(e, "no log"); continue
    print("==", e)
    for r in rs:
        print("step %6d  sim %.4f (%.2f deg)  real %.4f (%.2f deg)  combined %.4f" % (r["step"], r["sim/action_mae"], r["sim/joint_mae_deg"], r["real/action_mae"], r["real/joint_mae_deg"], r["combined/action_mae"]))
