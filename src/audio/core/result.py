from typing import Generic, TypeVar, ClassVar, Optional

from pydantic import BaseModel

from .app_code import ErrorCode


class AppException(Exception):
    def __init__(self, error_code: ErrorCode):
        super(AppException, self).__init__(error_code.message)
        self.error_code = error_code

    pass


T = TypeVar("T")


class R(BaseModel, Generic[T]):
    code: int = 200
    message: str = ""
    data: Optional[T] = None

    def is_fail(self):
        return self.code != ErrorCode.SUCCESS.code

    def to_dict(self):
        return {
            "code": self.code,
            "message": self.message,
            "data": self.data
        }

    @staticmethod
    def of(code, message):
        return R(code=code, data=None, message=message)

    @staticmethod
    def of_code(code: ErrorCode, data, message=None):
        return R(code=code.code, data=data, message=code.message if message is None else message)

    @staticmethod
    def ok(data=None):
        return R.of_code(ErrorCode.SUCCESS, data=data)

    @staticmethod
    def fail(code: ErrorCode):
        return R.of_code(code=code, data=None, message=code.message)

    @staticmethod
    def fail_with_code(code: int, message: str = ""):
        return R.of(code=code, message=message)

    @staticmethod
    def fail_with_msg(code: ErrorCode, message: str):
        return R.of_code(code=code, data=None, message=message)


# SUCCESS constant after the class definition
R.SUCCESS: ClassVar[R[None]] = R(code=ErrorCode.SUCCESS.code, message=ErrorCode.SUCCESS.message, data=None)
