import openai
import os
import logging
from typing import List, Dict, Union
from llms.base_llm import BaseLLM
from dotenv import load_dotenv
from prompt_convert import get_converter

# Load environment variables, for example DEEPSEEK_API_KEY
load_dotenv()

logger = logging.getLogger(__name__)

class DeepseekLLM(BaseLLM):
    """
    LLM implementation that calls the Deepseek Reasoner model through an OpenAI-compatible interface.
    """
    def __init__(self, model: str = "deepseek-reasoner", base_url: str = None, api_key: str = None, temperature=1.0, **kwargs):
        """
        Initialize Deepseek LLM.

        :param model: Model name. Defaults to 'deepseek-reasoner'.
        :param base_url: API URL. Defaults to None and is read from DEEPSEEK_API_BASE_URL first.
        :param api_key: API key. Defaults to reading from DEEPSEEK_API_KEY.
        :param temperature: Controls output diversity.
        """
        super().__init__()
        self.model_name = model
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.temperature = temperature
        self.base_url = base_url or os.getenv("DEEPSEEK_API_BASE_URL", "https://api.openai-proxy.org/v1")

        if not self.api_key:
            raise ValueError("Deepseek API key not provided or found in environment variable 'DEEPSEEK_API_KEY'")

        self.client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key)
        logger.info(f"Deepseek LLM initialized with model: {self.model_name}")

    def generate(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> str:
        """
        Generate text using Deepseek Reasoner.

        :param prompt: Input prompt, supporting string or message-list format.
        :param kwargs: Extra parameters passed to client.chat.completions.create.
        :return: Generated text and token count.
        """
        convert = get_converter("openai")  # Deepseek is OpenAI-compatible, so reuse the "openai" converter
        messages = convert.to_llm_input(prompt)

        request_params = {
            'model': self.model_name,
            'messages': messages,
            'temperature': self.temperature,
        }

        if kwargs:
            if not isinstance(kwargs, dict):
                raise ValueError("Kwargs must be of type dict!")
            request_params.update(kwargs)

        logger.debug(f"Generating response with Deepseek using model {self.model_name} and messages.")

        try:
            response = self.client.chat.completions.create(**request_params)
            generated_text, tokens = convert.from_llm_output(response)

        except openai.APIError as e:
            logger.error(f"Deepseek API error: {e}")
            raise e
        except Exception as e:
            logger.error(f"Unexpected error during Deepseek call: {e}")
            raise e

        return generated_text.strip(), tokens
