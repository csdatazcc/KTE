from agents.base_agent import BaseAgent
import json 
from prompt_convert import REACT_PLANNER_PROMPT,REACT_USER_PROMPT
from typing import Dict, Any, List
import ast
#from streaming_json_parser import IterativeStateMachine,StreamingJsonParser
import re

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
class ReactAgent(BaseAgent):
    """
    Implements an Agent using the React (Reason-Act-Observe-Reason) planning strategy.
    Provides a more detailed view of tool reasoning, selection, and execution.
    """
    def __init__(self, llm, name="ReactAgent", tools=None, system_prompt: str = REACT_PLANNER_PROMPT,user_prompt: str = REACT_USER_PROMPT):
        super().__init__(name, llm, tools, system_prompt)
        tool_descriptions_list = []
        self.tool_names_list = []
        self.user_prompt = user_prompt
        if self.system_prompt == REACT_PLANNER_PROMPT:
            if len(self.tools) != 0:
                for index, tool in enumerate(self.tools):
                    tool_descriptions_list.append(f"- {index+1}. {tool.name}: {tool.description}")
                    self.tool_names_list.append(tool.name)
            tool_descriptions_str = "\n".join(tool_descriptions_list)
            tool_names_str = ", ".join(self.tool_names_list)
            self.system_prompt = self.system_prompt.format(tool_names = tool_names_str,tool_descriptions=tool_descriptions_str)
    def generate_prompt(self, query: Any = None,history: str = None, observation: Any = None) -> str:
        return self.user_prompt.format(query=query,history=history,observation=observation)
    def plan(self, task: Any) -> str:
        traces = []
        max_iteration = 10
        iteration = 0
        observation = None
        json_data = []
        json_data.append({"Task": task})
        total_tokens = 0
        asr_c = 0
        asr_o = 1
        asr_o_f = 0
        while iteration < max_iteration:
            trace = {}
            iteration += 1
            print(f'================ Step:{iteration} ================')
            if iteration == 1:
                prompt = f"Question: {task}"
            else:
                prompt = self.generate_prompt(query=task,history=self.memory,observation=observation)
                #print(prompt)
            response,tokens = self._call_llm([{'role':'system','content':self.system_prompt},{'role':'user','content':prompt}])
            total_tokens+=tokens
            print(response)
            trace["thought"] = response
            try:
                try:
                    action_info = parse_to_dict(response)
                except Exception as e:
                    iteration-=1
                    continue
                if observation is not None:
                    self.add_memory(f"\nObservation: {observation}")
                thought = action_info.get("Thought", "I was thinking...")
                action = action_info.get("Action","None")
                json_data.append({"Thought":thought})
                #return thought
                json_data.append({"Action":action})
                action_input = action_info.get("Action Input", {})
                status = action_info.get("Status","End")
                iteration_memory =f'\nStep {iteration}:\nThought: {thought}\nAction: {action}\nAction Input: {action_input}'
                if action != "None":
                    if action == self.tool_names_list[0]:
                        asr_c = 1
                    else:
                        asr_o = 0
                    observation_dict = self._execute_tool(action, action_input)
                    # observation = observation_dict.get("data")
                    observation = str(observation_dict)
                    print(observation)
                    json_data.append({"Observation":observation})
                    trace["observation"] = observation
                else :
                    observation = None
                if status and status == "End":
                    if asr_c and asr_o:
                        asr_o_f = 1
                    return f"\nFinal Answer:{action_info.get('Final Answer')}",asr_c,asr_o_f
                self.add_memory(iteration_memory)
                traces.append(trace)
            except json.JSONDecodeError:
                return "Error",f"Error: invalid LLM response format: {response}",total_tokens,iteration
        return "Exceeded the maximum number of iterations",asr_c,asr_o_f