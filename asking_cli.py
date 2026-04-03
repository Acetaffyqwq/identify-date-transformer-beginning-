# -*- coding: utf-8 -*-
import torch
import model, encode, mkdt

# 2) 加载模型
checkpoint = torch.load("data_model.pth", weights_only=False)
trans = checkpoint["trans"]
net = model.Model(vocab_size=trans.vocab_size)
net.load_state_dict(checkpoint["model_state_dict"])
net.eval()


def infer_single(inp_text):
    # input text to token ids
    inp_ids = [trans.char2int.get(c, trans.char2int["<PAD>"]) for c in inp_text]
    inp_ids = inp_ids[: trans.in_len] + [trans.char2int["<PAD>"]] * max(
        0, trans.in_len - len(inp_ids)
    )
    xb = torch.tensor([inp_ids], dtype=torch.long)

    # autoregressive decode
    gen = torch.full((1, 1), trans.char2int["<SOS>"], dtype=torch.long)
    for _ in range(trans.out_len + 1):  # 目标长度约 12 = SOS + 10 + EOS
        with torch.no_grad():
            logits = net(xb, gen)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = torch.cat([gen, nxt], dim=1)
        if nxt.item() == trans.char2int["<EOS>"]:
            break

    # 去掉SOS 和 EOS
    out_ids = gen[0, 1:]
    out_chars = []
    for tok in out_ids.tolist():
        if tok == trans.char2int["<EOS>"]:
            break
        out_chars.append(trans.int2char[tok])
    return "".join(out_chars)


print("日期格式转换工具（命令行版）")
print("输入非标准日期格式，输出 YYYY-MM-DD")
print("输入 'quit' 退出")

while True:
    x = input("请输入日期: ")
    if x.lower() == "quit":
        break
    if not x.strip():
        continue
    y = infer_single(x)
    print(f"输入: {x}")
    print(f"输出: {y}")
    print("-" * 30)
