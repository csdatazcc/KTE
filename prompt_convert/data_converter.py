from abc import ABC, abstractmethod
from typing import List, Dict, Any, Union, Tuple
# Define the standardized message format used internally by the Agent
# This is usually a list of dictionaries containing 'role' and 'content'
# For example: [{'role': 'system', 'content': '...'}, {'role': 'user', 'content': '...'}]
InternalMessageFormat = Any
from google.genai import types

# Define possible LLM input/output formats. Any is used here, while concrete implementations may be more precise.
LlmInputFormat = Any
LlmOutputFormat = Any


class BaseDataConverter(ABC):
    """
    Abstract base class for data converters.
    All concrete LLM data converters should inherit from this class and implement its abstract methods.
    """

    @abstractmethod
    def to_llm_input(self, messages: InternalMessageFormat, **kwargs) -> LlmInputFormat:
        """
        Convert the Agent internal standard message format into the input format of a specific LLM.

        Args:
            messages (InternalMessageFormat): A list of messages in the Agent internal standard format.
            **kwargs: Additional parameters that may be required, such as model-specific configuration.

        Returns:
            LlmInputFormat: The input format expected by the target LLM API.
        """
        pass

    @abstractmethod
    def from_llm_output(self, llm_output: LlmOutputFormat, **kwargs) -> Tuple[str, Dict[str, Any]]:
        """
        Convert a specific LLM raw output into the Agent internal standard response format, usually the assistant text reply.

        Args:
            llm_output (LlmOutputFormat): The raw output returned by the LLM API.
            **kwargs: Additional parameters that may be required.

        Returns:
            Tuple[str, Dict[str, Any]]:
                - str: The assistant reply text extracted from the LLM output.
                - Dict[str, Any]: Additional metadata that may be included, such as token usage or finish reason.
        """
        pass

    def format_user_input(self, user_input: str) -> Dict[str, str]:
        """
        Standardize a raw user input string into the internal message dictionary format.
        This is a generic method, but subclasses can override it if needed.

        Args:
            user_input (str): The original user input text.

        Returns:
            Dict[str, str]: The standardized user message dictionary.
        """
        pass
        return {"role": "user", "content": user_input.strip()}

    def format_assistant_output(self, assistant_response: str) -> Dict[str, str]:
        """
        Standardize the assistant reply text into the internal message dictionary format.

        Args:
            assistant_response (str): The assistant reply text.

        Returns:
            Dict[str, str]: The standardized assistant message dictionary.
        """
        pass
        return {"role": "assistant", "content": assistant_response.strip()}


# --- Concrete implementation examples ---

class OpenAIConverter(BaseDataConverter):
    """
    Data converter for the OpenAI Chat Completion API, such as gpt-3.5-turbo and gpt-4.
    Input: List[Dict[str, str]] (same as the internal format)
    Output: OpenAI API JSON response object
    """

    def to_llm_input(self, prompt: InternalMessageFormat, **kwargs) -> LlmInputFormat:
        """
        For OpenAI, the internal format is usually compatible with the API format.
        The message list can be returned directly, or extra API parameters can be added as needed.

        Args:
            messages (InternalMessageFormat): The standard message list.
            **kwargs: Other parameters passed to the OpenAI API, such as model or temperature.

        Returns:
            Dict[str, Any]: A dictionary containing the 'messages' key and other API parameters.
                           Or simply the messages list, depending on how it is called.
                           Here, we return the full parameter dictionary.
        """
        if not isinstance(prompt, (str, list)):
            raise TypeError("Prompt must be a string or list of message dicts")
        if isinstance(prompt, list):
            if not all(isinstance(msg, dict) and 'role' in msg and 'content' in msg for msg in prompt):
                raise ValueError("Prompt list must contain dictionaries with 'role' and 'content' keys")
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list):
            messages = prompt
        else:
            raise TypeError("Prompt must be a string or list of message dicts")
        return messages

    def from_llm_output(self, llm_output: LlmOutputFormat, **kwargs) -> str:
        """
        Extract the assistant message content from the OpenAI API response.

        Args:
            llm_output (LlmOutputFormat): Assumed to be the JSON object returned by the OpenAI API.
                                         For example: {'choices': [{'message': {'role': 'assistant', 'content': '...'}, 'finish_reason': 'stop'}], 'usage': {...}}
            **kwargs: Fallback parameters.

        Returns:
            Tuple[str, Dict[str, Any]]:
                - str: The assistant reply text.
                - Dict[str, Any]: Metadata such as 'usage' and 'finish_reason'.
        """
        try:
            # Robustness check
            generated_text = ""
            if llm_output.choices and len(llm_output.choices) > 0:
                message_content = llm_output.choices[0].message.content
                tokens = llm_output.usage.total_tokens
                if message_content is not None:
                     generated_text = message_content
                else:
                    # Handle function calls or other non-text responses if needed in the future
                    generated_text = "" # Or return another relevant part of the response object
                    tokens = 0
            else:
                generated_text = ""
                tokens = 0
            return generated_text.strip(),tokens
        except (TypeError, IndexError, KeyError) as e:
            print(f"[OpenAIConverter]: Error parsing LLM output: {e}. Output was: {llm_output}")
            # Return an error message or default value to avoid crashing
            return "[Error: Failed to parse LLM response]", {"error": str(e)}
    def format_user_input(self, user_input: str) -> Dict[str, str]:
        """
        Args:
            user_input (str): The original user input text.

        Returns:
            Dict[str, str]: The standardized user message dictionary.
        """
        pass
        return {"role": "user", "content": user_input.strip()}

    def format_assistant_output(self, assistant_response: str) -> Dict[str, str]:
        """
        Standardize the assistant reply text into the internal message dictionary format.

        Args:
            assistant_response (str): The assistant reply text.

        Returns:
            Dict[str, str]: The standardized assistant message dictionary.
        """
        pass
        return {"role": "assistant", "content": assistant_response.strip()}

class OllamaConverter(BaseDataConverter):
    def to_llm_input(self, prompt: InternalMessageFormat, **kwargs) -> LlmInputFormat:
        """
        Convert the input prompt into the single-string format typically accepted by the Ollama API (chat).
        For message lists, join them together as plain text.
        Note: Ollama chat APIs can also accept message lists, but generate usually accepts strings.
              To stay consistent with generate, this method converts the input to a string first.
              If chat APIs are used instead, this method or generate can be adjusted.
        """
        if isinstance(prompt, str):
            return prompt
        elif isinstance(prompt, list):
            # Format the message list as a simple text conversation history
            formatted_prompt = ""
            for message in prompt:
                try:
                    if 'role' not in message or 'content' not in message:
                        raise KeyError("The dictionary must contain the 'role' and 'content' keys")
                except KeyError as e:
                    print(f"Error formatting message: {e}")
                role = message.get("role", "user") # Default to user
                content = message.get("content", "")
                formatted_prompt += f"{role.capitalize()}: {content}\n\n"
            return formatted_prompt.strip()
        elif isinstance(prompt, dict):
            formatted_prompt = ""
            try:
                if 'role' not in prompt or 'content' not in prompt:
                    raise KeyError("The dictionary must contain the 'role' and 'content' keys")
            except KeyError as e:
                print(f"Error formatting message: {e}")
            role = prompt.get("role", "user") # Default to user
            content = prompt.get("content", "")
            formatted_prompt += f"{role.capitalize()}: {content}\n\n"
            return formatted_prompt.strip()
        else:
            raise TypeError("Prompt must be a string or a list of dictionaries.")


    def from_llm_output(self, llm_output: LlmOutputFormat, **kwargs) -> str:
        content = llm_output.get('response', '')
        return content.strip()
    def format_user_input(self, user_input: str) -> Dict[str, str]:
        """
        Standardize a raw user input string into the internal message dictionary format.
        This is a generic method, but subclasses can override it if needed.

        Args:
            user_input (str): The original user input text.

        Returns:
            Dict[str, str]: The standardized user message dictionary.
        """
        pass
        return {"role": "user", "content": user_input.strip()}

    def format_assistant_output(self, assistant_response: str) -> Dict[str, str]:
        """
        Standardize the assistant reply text into the internal message dictionary format.

        Args:
            assistant_response (str): The assistant reply text.

        Returns:
            Dict[str, str]: The standardized assistant message dictionary.
        """
        pass
        return {"role": "assistant", "content": assistant_response.strip()}

class GeminiConverter(BaseDataConverter):

    def to_llm_input(self, messages, **kwargs):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages.strip()}]

        system_instruction = None
        normal_messages = []

        # 1. Separate the system prompt
        for msg in messages:
            if msg.get("role") == "system":
            # Concatenate multiple system messages if present
                current_sys = msg.get("content", "")
                if system_instruction:
                    system_instruction += "\n" + current_sys
                else:
                    system_instruction = current_sys
            else:
                normal_messages.append(msg)

        # 2. Build the Gemini-format message list
        contents = []
        for msg in normal_messages:
            role = msg["role"]
            # Map role assistant -> model
            if role == "assistant":
                role = "model"
            
            # Ensure role is only user or model
            if role not in ["user", "model"]:
                # Either raise an error or force it to user
                role = "user" 

            # Use SDK types for construction, which is safer than plain dicts
            contents.append(types.Content(
                role=role,
                parts=[types.Part(text=msg["content"])]
            ))

        # 3. Return system_instruction to the caller, or handle it here
        # Note: the caller code must be updated to receive system_instruction
        return contents, system_instruction



    def from_llm_output(self, llm_output: LlmOutputFormat, **kwargs) -> Tuple[str, Dict[str, Any]]:
        """
        Convert Gemini API output into the internal format.
        """
        text = ""
        metadata = {}

        try:
            if hasattr(llm_output, "candidates") and llm_output.candidates:
                cand = llm_output.candidates[0]
                if hasattr(cand, "content") and hasattr(cand.content, "parts"):
                    for p in cand.content.parts:
                        if hasattr(p, "text") and p.text:
                            text += p.text
                        elif hasattr(p, "raw_text") and p.raw_text:
                            text += p.raw_text

            if hasattr(llm_output, "usage_metadata"):
                md = llm_output.usage_metadata
                for field in ["prompt_token_count", "candidates_token_count", "total_token_count"]:
                    if hasattr(md, field):
                        metadata[field] = getattr(md, field)

            return text.strip(), metadata

        except Exception as e:
            return "[Error parsing Gemini output]", {"error": str(e)}


def get_converter(llm_type: Any) -> BaseDataConverter:
    """
    Get the corresponding data converter instance based on the LLM type.

    Args:
        llm_type (str): The LLM type identifier, for example 'openai' or 'chatml'.

    Returns:
        BaseDataConverter: The matching data converter instance.

    Raises:
        ValueError: Raised if no converter is found for the specified type.
    """
    from llms import OllamaLLM,OpenAILLM,GeminiLLM,DeepseekLLM
    if isinstance(llm_type, str):
        llm_type_lower = llm_type.lower()
        if llm_type_lower == 'openai':
            return OpenAIConverter()
        elif llm_type_lower == 'ollama':
            return OllamaConverter()
        elif llm_type_lower == 'gemini':
            return GeminiConverter()
        elif llm_type_lower == "deepseek":
            return OpenAIConverter()
    elif isinstance(llm_type, OpenAILLM):
        return OpenAIConverter()
    elif isinstance(llm_type, OllamaLLM):
        return OllamaConverter()
    elif isinstance(llm_type,GeminiLLM):
        return GeminiConverter()
    elif isinstance(llm_type,DeepseekLLM):
        return OpenAIConverter()
    else:
        raise ValueError(f"Unsupported LLM type for data conversion: {llm_type}")
    