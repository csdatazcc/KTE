from abc import ABC, abstractmethod

class BaseTool(ABC):
    """
    Abstract base class for all tool classes.
    Each tool must define a name, description, and execution method.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """The unique name of the tool. The Agent uses this name to select the tool."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """
        A clear description of the tool functionality.
        This is critical for the Agent, which uses the description to decide when to call the tool.
        The description should clearly state what the tool does and what input it expects.
        """
        pass

    @abstractmethod
    def run(self, action_input: str) -> str:
        """
        Execute the core tool logic.
        :param action_input: The input string received from the Agent that is required to run the tool.
        :return: The string representation of the tool execution result.
        """
        pass