class AppError(Exception):
    """Base for domain errors; carries an HTTP status for the API layer."""

    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnsupportedFileError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class EmptyDocumentError(AppError):
    status_code = 422


class NotFoundError(AppError):
    status_code = 404


class LLMError(AppError):
    status_code = 502
