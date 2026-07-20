from enum import Enum


class ErrorCode(Enum):
    # 成功
    SUCCESS = (200, "")
    ILLEGAL_PARAMETER = (901, "参数错误")
    SYSTEM_ERROR = (500, "系统异常")

    ASR_FAILED = (50060, "ASR识别失败")

    def __init__(self, code, message):
        self.code = code
        self.message = message

    def __str__(self):
        return f"{self.code}: {self.message}"

    def ok(self):
        return self.code == 200
