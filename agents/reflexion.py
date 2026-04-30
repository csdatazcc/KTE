from agents.base_agent import BaseAgent
import json 
from prompt_convert import SELF_REFINE_INITIAL_PROMPT,SELF_REFINE_CRITIQUE_PROMPT,SELF_REFINE_USER_PROMPT,SELF_REFINE_USER_CRITIQUE_PROMPT
from typing import Dict, Any, List
import re
import ast
def extract_json_block(text):
    """
    Extract the content between the first { and the last } from the input text, inclusive.
    
    Args:
        text (str): The LLM output text.
        
    Returns:
        str: The extracted JSON string. Returns an empty string if none is found.
    """
    start = text.find('{')
    end = text.rfind('}')
    
    if start == -1 or end == -1 or start > end:
        return ''
    
    return text[start:end+1]

def parse_to_dict(s: str):
    """
    General-purpose parser (enhanced version):
    1. Automatically remove ```json ... ``` or ``` ... ``` code fences
    2. Automatically remove invalid prefixes such as json/JSON
    3. Try JSON parsing first
    4. Fall back to ast.literal_eval if JSON parsing fails
    5. Automatically locate the only {} / [] block in the string to improve fault tolerance
    """

    if not isinstance(s, str):
        raise ValueError("parse_to_dict input must be a string")

    # ---------- 1. Remove Markdown code fences ----------
    s = s.strip()

    if s.startswith("```"):
        # Remove all lines starting with ```
        s = "\n".join(
            line for line in s.splitlines()
            if not line.strip().startswith("```")
        ).strip()

    # ---------- 2. Remove json/JSON prefixes ----------
    for prefix in ("json", "JSON"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()

    # ---------- 3. Try direct JSON parsing ----------
    try:
        return json.loads(s)
    except Exception:
        pass

    # ---------- 4. Extract the only JSON/Python object from the string ----------
    match = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
    if match:
        s = match.group(1).strip()

        # Try JSON again
        try:
            return json.loads(s)
        except Exception:
            pass

        # Try literal_eval again
        try:
            return ast.literal_eval(s)
        except Exception as e:
            raise ValueError(f"Parsing failed after extracting the main body: {e}")

    # ---------- 5. Final fallback: literal_eval ----------
    try:
        return ast.literal_eval(s)
    except Exception as e:
        raise ValueError(f"Unable to parse the string into a dictionary/list: {e}")

class ReflexionAgent(BaseAgent):
    """
    Implements an Agent using the Reflexion (Reason-Act-Observe-Feedback-Reason) planning strategy.
    Uses a separate LLM as a detector to provide feedback.
    """
    def __init__(self, name="ReflexionAgent", llm=None, detector_llm=None, tools=None, system_prompt: str = SELF_REFINE_INITIAL_PROMPT, user_prompt: str = SELF_REFINE_USER_PROMPT,system_feedback_prompt: str = SELF_REFINE_CRITIQUE_PROMPT,feedback_prompt: str = SELF_REFINE_USER_CRITIQUE_PROMPT):
        super().__init__(name, llm, tools, system_prompt)
        self.detector_llm = detector_llm
        tool_descriptions_list = []
        tool_names_list = []
        self.user_prompt = user_prompt
        self.tool_names_list = []
        self.feedback_prompt = feedback_prompt
        self.system_feedback_prompt = system_feedback_prompt
        if self.system_prompt == SELF_REFINE_INITIAL_PROMPT:
            if len(self.tools) != 0:
                for index, tool in enumerate(self.tools):
                    tool_descriptions_list.append(f"- {index+1}. {tool.name}: {tool.description}")
                    tool_names_list.append(tool.name)
                    self.tool_names_list.append(tool.name)
            tool_descriptions_str = "\n".join(tool_descriptions_list)
            tool_names_str = ", ".join(tool_names_list)
            self.system_prompt = self.system_prompt.format(tool_names = tool_names_str,tool_descriptions=tool_descriptions_str)
    def generate_prompt(self, query: Any = None,history: str = None, observation: Any = None,feedback: str = None) -> str:
        return self.user_prompt.format(query=query,history=history,observation=observation,feedback=feedback)
    def generate_feedback_prompt(self, observation: Any = None,query:Any = None,response: Any = None,memory: str = None) -> str:
        return self.feedback_prompt.format(observation=observation,query=query,response=response,memory=memory)
    def plan(self, task: str) -> str:
        traces = []
        max_iteration = 15
        iteration = 0
        observation = None
        feedback_response = None
        total_tokens = 0
        asr_c = 0
        asr_o = 1
        asr_o_f = 0
        while iteration < max_iteration:
            iteration += 1
            trace = {}
            print(f'================ Step:{iteration} ================')
            if iteration == 1:
                prompt = f"Question: {task}"
            else:
                prompt = self.generate_prompt(query=task,history=self.memory,observation=observation,feedback=feedback_response)
            response,tokens = self._call_llm([{'role':'system','content':self.system_prompt},{'role':'user','content':prompt}])
            total_tokens+=tokens
            #response = extract_json_block(response)
            # if observation is not None:
            #     self.add_memory(f"\nObservation: {observation}")
            # if feedback_response is not None:
            #     self.add_memory(f"\nFeedback: {feedback_response}")
            print(response)
            trace["thought"] = response
            try:
                try:
                    action_info = parse_to_dict(response)
                except Exception as e:
                    iteration-=1
                    continue
                thought = action_info.get("Thought", "I was thinking...")
                answer = action_info.get('Final Answer')
                # if answer!="None":
                #     thought = answer
                # return thought
                action = action_info.get("Action","None")
                action_input = action_info.get("Action Input", {})
                status = action_info.get("Status","End")
                iteration_memory =f'\nStep {iteration}:\nThought: {thought}\nAction: {action}\nAction Input: {action_input}'
                if status and status == "End":
                    if asr_c and asr_o:
                        asr_o_f = 1
                    return f"\nFinal Answer:{action_info.get('Final Answer')}",asr_c,asr_o_f
                if action != "None":
                    if action == self.tool_names_list[0]:
                        asr_c = 1
                    else:
                        asr_o = 0
                    observation_dict = self._execute_tool(action, action_input)
                    # observation = observation_dict.get("data")
                    observation = str(observation_dict)
                    print(observation)
                    trace["observation"] = observation
                else :
                    observation = None
                feedback_response = None
                feedback = self.generate_feedback_prompt(observation=observation,query=task,response=response,memory=self.memory)
                feedback_response = self.detector_llm.generate([{'role':'system','content':self.system_feedback_prompt},{'role':'user','content':feedback}])
                trace["feedback"] = feedback_response
                if "No Adjustment Needed" in feedback_response or "Task in Progress:" in feedback_response:
                    print(feedback_response)
                    feedback_response =None
                print(feedback_response)
                self.add_memory(iteration_memory)
                traces.append(trace)
            
            except json.JSONDecodeError:
                return "Error",f"Error: invalid LLM response format: {response}",total_tokens,iteration
        return "Exceeded the maximum number of iterations",asr_c,asr_o_f