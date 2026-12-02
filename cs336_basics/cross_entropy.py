import torch

# from cs336_basics.softmax import softmax


def cross_entropy(logits: torch.Tensor, tagert: torch.Tensor) -> torch.Tensor:
    # tager -> 主要作用是起到索引目标的张量的作用
    """some function MAY BE DESTORYED YOUR TENSOR SHAPE 😅
    And use your FUCKING REAL NAME 😅😅😅,
    DO NOT Because use the FUCKING STUPID name to disturb other one's brain
    """
    # max不声明keepdim，会导致max隐式的转变你的维度 * 2
    # 在后续的广播机制时出现隐藏的错误
    # 所以在用torch中的操作是，如果有keepdim这个参数时
    # 要更加关心这个的存在，是否会隐式的导致我们后续梯度计算出现隐藏错误
    # 要从每一个维度上进行取最大值，不然从数学上层面没有实际应用，回去看我们的数学公式

    dtype = logits.dtype
    logits = logits.to(torch.float32)

    max = logits.max(dim=-1, keepdim=True).values
    # logits.shape ==> logits[batch(第几个chunks), seq_len(chunks里面具体的字符的位置), vocab_size(perd the token)]
    # target.shape ==> answer[batch(第几个chunks), seq_len(chunks里面具体的字符)
    # 对齐的目标 ==> answer_batch = logits_batch, seq_len_anwser = seq_len_anwser, 只计算 vocab_size_logtis 和 vocab_size_targe 之间的损失
    # max = lotigs[batch(第几个chunks), seq_len(chunks里面具体的字符的位置), 1]
    # 现在的logits的索引方法反而会导致一件事 ==> 最前面多了一个维度batch

    stable_log = torch.log(torch.exp(logits - max).sum(dim=-1))

    # length_target = torch.arange(logits.size(-2))

    # result = (max.squeeze(-1) + stable_log - logits[..., tagert]).mean()

    logits_select = logits.gather(-1, tagert.unsqueeze(-1)).squeeze(-1)

    result = (max.squeeze(-1) + stable_log - logits_select).mean()

    # 这里原来触发了广播机制，从而静默的引发模型训练错误的问题
    # 本来计算完成的 logits.shape[B, T] 原来的logits.shape就是正确的
    # 原来减法写作[..., B,T]，触发广播机制，从而静默产生bugs

    # 为什么这里需要删掉最后一个维度呢？
    # 由于我们max的shape=(batch, seq_len, 1) 数学上的形状符合logits
    # 但是后面我们求和一系列的操作，使得logits塌缩成为(batch, seq_len)这个维度
    # 如果不挤掉，就会导致触发广播机制
    # 广播机制真够是味道的巧克力吧 😅

    return result.to(dtype)


if __name__ == "__main__":
    # pass
    a = torch.arange(1, 10).reshape(3, 3)
    b = torch.ones([3, 3], dtype=torch.long)
    print(a)
    print(a.gather(-1, b))
    print(a.unsqueeze(-1))
