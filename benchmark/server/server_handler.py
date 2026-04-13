from abc import ABC, abstractmethod


class ServerHandler(ABC):
    @abstractmethod
    def get_server_name(self) -> str:
        pass

    @abstractmethod
    def start_server(self):
        pass

    @abstractmethod
    def stop_server(self):
        pass

    @abstractmethod
    def handle_result(self, data, duration=None):
        pass

    @abstractmethod
    def get_result(self) -> float:
        pass
