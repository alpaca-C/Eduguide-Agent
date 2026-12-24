# Mock LLM responses for BDD testing (zero API cost)

import json
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Canned responses matching the extractor's JSON format
# ---------------------------------------------------------------------------

# Quotes must appear verbatim in tests/fixtures/sample.txt — the extractor
# drops any concept or relation it cannot locate in the corpus.
EXTRACTION_RESPONSE = json.dumps({
    "cs": [
        {"n": "Python", "d": "解释型面向对象高级编程语言", "c": "concept", "f": 0,
         "q": "Python是一种解释型、面向对象的高级编程语言"},
        {"n": "变量", "d": "Python中不需要声明类型的数据容器", "c": "concept", "f": 0,
         "q": "Python中的变量不需要声明类型"},
        {"n": "缩进", "d": "Python语法的核心，表示代码块的层级关系", "c": "concept", "f": 0,
         "q": "缩进是Python语法的核心，表示代码块的层级关系"},
        {"n": "机器学习", "d": "通过数据和算法让计算机从经验中学习的AI分支", "c": "concept", "f": 0,
         "q": "机器学习是人工智能的一个分支，通过数据和算法让计算机从经验中学习"},
        {"n": "监督学习", "d": "使用标注数据进行训练的机器学习方法", "c": "method", "f": 0,
         "q": "监督学习使用标注数据进行训练"},
        {"n": "深度学习", "d": "使用多层神经网络进行特征提取的机器学习子领域", "c": "method", "f": 0,
         "q": "深度学习是机器学习的一个子领域，使用多层神经网络进行特征提取"},
        {"n": "神经网络", "d": "深度学习的核心组件", "c": "concept", "f": 0,
         "q": "使用多层神经网络进行特征提取"},
    ],
    "rs": [
        {"s": "缩进", "t": "Python", "y": "part_of",
         "q": "缩进是Python语法的核心，表示代码块的层级关系"},
        {"s": "监督学习", "t": "机器学习", "y": "part_of",
         "q": "监督学习使用标注数据进行训练"},
        {"s": "深度学习", "t": "机器学习", "y": "part_of",
         "q": "深度学习是机器学习的一个子领域，使用多层神经网络进行特征提取"},
        {"s": "神经网络", "t": "深度学习", "y": "used_in",
         "q": "使用多层神经网络进行特征提取"},
    ]
}, ensure_ascii=False)

QA_RESPONSE = """Python是一种解释型、面向对象的高级编程语言。根据资料，它的主要特点包括：

1. **简洁的语法** - Python以缩进定义代码块，语法清晰
2. **强大的标准库** - 内置丰富的功能模块
3. **广泛应用** - 在Web开发、数据科学和AI领域都有应用

资料还提到，Python中的变量不需要声明类型，这也是其灵活性的体现。"""

EXTRACTION_EMPTY_RESPONSE = json.dumps({
    "concepts": [],
    "relations": [],
}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Mock factory
# ---------------------------------------------------------------------------

class MockLLMResponse:
    """Simulates an LLM response object."""
    def __init__(self, content: str):
        self.content = content


def create_mock_llm(response_content: str = EXTRACTION_RESPONSE):
    """Create a mock ChatOpenAI with canned async response."""
    async def _fake_ainvoke(*_args, **_kwargs):
        return MockLLMResponse(response_content)

    mock = MagicMock()
    mock.ainvoke = AsyncMock(side_effect=_fake_ainvoke)
    mock.invoke.return_value = MockLLMResponse(response_content)
    return mock


def patch_llm_with_response(response_content: str = EXTRACTION_RESPONSE):
    """Context manager that patches ChatOpenAI to return a canned response."""
    def mock_init(*args, **kwargs):
        return create_mock_llm(response_content)
    return patch("langchain_openai.ChatOpenAI", side_effect=mock_init)
