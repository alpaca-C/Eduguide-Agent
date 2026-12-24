"""Synthetic fixtures shared by the driver and its isolated target."""

BOOK = "transactions.txt"
TOPICS = (
    ("原子性", "事务的所有操作一起提交或一起回滚"),
    ("持久性", "事务提交之后可使用重做日志恢复修改"),
    ("一致性", "事务应保持数据库完整性约束"),
    ("隔离性", "并发执行事务时控制读写的互相影响"),
)
READS = {
    "health": ("/api/health", "status"),
    "sessions": ("/api/sessions", "sessions"),
    "catalog": ("/api/knowledge/catalog", "documents"),
    "mistakes": ("/api/practice/mistakes", "mistakes"),
}
CHATS = {
    "greeting": ("你好！", "trivial"),
    "qa": ("教材如何定义事务的原子性？", "reasoning"),
    "plan": ("先分别查明提交前和提交后的恢复原则，再分析一笔转账两阶段断电该怎样处理。", "calculating"),
}
COMPONENTS = ("dense", "hybrid", "parse", "index")
GROUPS = {
    "read": list(READS),
    "chat": list(CHATS),
    "rag": ["dense", "hybrid"],
    "documents": ["upload", "parse", "index"],
    "practice": ["grade", "mistakes"],
    "mixed": ["qa", "sessions", "grade", "catalog", "plan", "qa", "health", "hybrid", "upload", "greeting"],
}
GROUPS["all"] = [*READS, *CHATS, *COMPONENTS, "grade", "upload"]


def select(spec):
    cases = []
    for name in spec.split(","):
        name = name.strip()
        if name in GROUPS:
            cases.extend(GROUPS[name])
        elif name in GROUPS["all"]:
            cases.append(name)
        else:
            raise ValueError(f"Unknown scenario: {name}")
    return cases


def document(paragraphs):
    return "\n\n".join(
        f"例 {i}  {name}：{text}。假设账户 A 向账户 B 转账 {i + 1} 元，请判断恢复方式。"
        for i in range(paragraphs)
        for name, text in [TOPICS[i % len(TOPICS)]]
    )
