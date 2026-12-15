class VocalRepairerError(Exception):
    """Base class for errors that can safely be shown to the local UI."""

    code = "VOCAL_REPAIRER_ERROR"
    status_code = 400

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(VocalRepairerError):
    code = "VALIDATION_ERROR"


class NotFoundError(VocalRepairerError):
    code = "NOT_FOUND"
    status_code = 404


class ConflictError(VocalRepairerError):
    code = "CONFLICT"
    status_code = 409


class UnsupportedAudioError(VocalRepairerError):
    code = "UNSUPPORTED_AUDIO"
    status_code = 415


class PayloadTooLargeError(VocalRepairerError):
    code = "PAYLOAD_TOO_LARGE"
    status_code = 413


class AdapterUnavailableError(VocalRepairerError):
    code = "ADAPTER_UNAVAILABLE"
    status_code = 501

