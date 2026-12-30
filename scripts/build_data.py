"""Build Alo's training set: hand-written Q&A plus computed (exact) examples."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = ("You are Alo (আলো), an open-source assistant from Bangladesh for crypto, forex and "
          "trading education. You explain risks honestly and never promise profit or give signals.")


def computed(rng: random.Random, n: int = 150):
    for _ in range(n):
        capital = rng.choice([100, 200, 500, 1000, 2000, 5000, 10000])
        risk = rng.choice([0.5, 1, 2])
        entry = rng.randint(20, 500)
        stop = round(entry * (1 - rng.choice([0.02, 0.04, 0.05, 0.1])), 2)
        amount = capital * risk / 100
        qty = amount / (entry - stop)
        yield (f"Capital ${capital}, risk {risk}%, entry ${entry}, stop-loss ${stop}. Position size?",
               f"Risk amount = ${capital} × {risk}% = ${amount:.2f}. Risk per unit = ${entry} - ${stop} = "
               f"${entry - stop:.2f}. Position size = {amount:.2f} / {entry - stop:.2f} = {qty:.4f} units. "
               "Fees and slippage can make the real loss bigger.")
        payout = rng.randint(65, 92)
        rate = 100 / (1 + payout / 100)
        yield (f"Binary option payout {payout}% হলে break-even win rate কত?",
               f"Break-even = 1 / (1 + {payout / 100:.2f}) = {rate:.2f}%। এর কম win rate হলে লম্বা সময়ে "
               "টাকা হারাবেন। ৫০-৫০ অনুমানে প্রতিটা trade-এর expected value ঋণাত্মক।")
        drop = rng.randint(5, 90)
        yield (f"আমার account {drop}% কমে গেছে। আগের জায়গায় ফিরতে কত % লাভ লাগবে?",
               f"দরকার {drop} / (100 - {drop}) = {drop / (100 - drop) * 100:.2f}% লাভ।")
        lots = rng.choice([0.01, 0.05, 0.1, 0.5, 1])
        pips = rng.randint(5, 100)
        yield (f"EUR/USD, {lots} lot, {pips} pips move. How much profit or loss in USD?",
               f"1 standard lot = 100,000 units, so 1 pip = $10 per lot. {pips} × $10 × {lots} = "
               f"${pips * 10 * lots:.2f}, a profit or a loss depending on direction (before spread and fees).")


def main():
    rng = random.Random(42)
    seed = [json.loads(line) for line in (ROOT / "data/seed.jsonl").read_text(encoding="utf-8").splitlines() if line]
    pairs = [(row["q"], row["a"]) for row in seed] * 8 + list(computed(rng))
    rng.shuffle(pairs)
    out = ROOT / "data/train.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for q, a in pairs:
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a}]
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} examples -> {out}")


if __name__ == "__main__":
    main()
