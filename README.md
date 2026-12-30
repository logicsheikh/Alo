<div align="center">

# 🕯️ Alo (আলো)

**An open-source AI model from Bangladesh for crypto, forex and trading education.**

[![Train Alo](https://github.com/logicsheikh/Alo/actions/workflows/train.yml/badge.svg)](https://github.com/logicsheikh/Alo/actions/workflows/train.yml)

</div>

> [!WARNING]
> Education only, not financial advice. Alo is a very small early model and can be wrong. Bangladesh Bank does not permit cryptocurrency trading, and binary options carry a high risk of loss and fraud. Check the current law before you trade.

## বাংলায়

Alo crypto, forex, binary trading-এর ঝুঁকি আর risk management শেখায়। এটা signal দেয় না, লাভের নিশ্চয়তাও দেয় না।

## How it is built

- Base model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0)
- Method: LoRA fine-tuning. Alo is a fine-tune, not a model trained from zero.
- Data: hand-written Q&A in `data/seed.jsonl` plus computed examples (position size, break-even, drawdown, pips)
- Training: GitHub Actions on CPU

## Train

Open **Actions → Train Alo → Run workflow**. When it finishes, download the `alo-lora` artifact.

Locally or on Colab:

```bash
pip install -r requirements.txt
python scripts/build_data.py
python train.py
python chat.py "Stop-loss কী?"
```

## Contribute

Add lines to `data/seed.jsonl`: `{"q": "question", "a": "answer"}`. Keep answers accurate and never add signals or profit promises.

## Author

**Likhon Sheikh** · [GitHub](https://github.com/logicsheikh) · [Telegram](https://t.me/likhonsheikh)

## License

Code and data: [MIT](LICENSE). Base model: Apache 2.0.
