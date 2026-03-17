from typing import Any, Mapping, Dict, List, Optional

import requests
from requests.exceptions import RequestException
from agentenv.controller import BaseEnvClient, BaseTask, BaseAdapter
from agentenv.controller.types import ConversationMessage, StepOutput

SEARCH_QA_INSTRUCTION = """
Interact with a search engine to solve complex information-seeking tasks. You are an intelligent agent and your target is to perform search queries to gather information and provide a final answer. At the beginning of your interactions, you will be given a target question. For each turn, you will be given an observation (either the initial question or the results of a previous search).

In each turn, you should choose from two modes of output: "THOUGHT" or "ACTION". 

1. If you choose "THOUGHT", you should first analyze the current observation, identify what information is missing, and plan your search strategy, then output your action. Your output must strictly follow this format:
Thought:
[your thoughts]

Action:
[your action]

2. If you choose "ACTION", you should directly output the action for this turn. Your output must strictly follow this format:
Action:
[your action]

Available Actions:
- <search>query</search>: Use this to query the search engine.
- <answer>response</answer>: Use this only when you have gathered sufficient information to fulfill the task. This action terminates the interaction.

Reminder:
1. You should conduct evidence-grounded reasoning. If evidence is insufficient, DO NOT guess or use common sense knowledge as evidence. If evidence is insufficient after multiple searches, response with <answer>insufficient evidence</answer> under `Action:`.
2. The action must be chosen from the available tags provided (<search> or <answer>). Any actions outside these tags will be regarded as illegal.
3. If you issue a <search>, do not anticipate the answer; wait for the observation to be updated with <information> from the search engine.
"""

class SearchQAEnvClient(BaseEnvClient):

    adapter_cls = BaseAdapter

    conversation_start = (
            ConversationMessage(
                {
                    "from": "human",
                    "loss": None,
                    "value":SEARCH_QA_INSTRUCTION,
                }
            ),
            ConversationMessage({"from": "gpt", "loss": False, "value": "Ok."}),
    )

    def __init__(
        self, 
        env_server_base: str, 
        data_len: int, 
        is_eval: bool = True,
        test_data_start_index: int = -1,
        *args, 
        timeout: int = 300, 
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.env_server_base = env_server_base
        self.timeout = timeout
        self.data_len = data_len
        self.is_eval = is_eval
        self.test_data_start_index = test_data_start_index
        assert self.test_data_start_index in [130881, 29190] , "test_data_start_index must be 130881 or 29190"

        self.id = 0
        data = dict()
        data['id'] = 0
        ok = requests.post(
            f"{self.env_server_base}/create",
            json=data,
            timeout=self.timeout,
        )
        if ok.status_code != 200:
            raise RequestException(f"Failed to create environment: {ok}")

        self.env_id = ok.json()

    def __len__(self):
        return self.data_len

    def _post(self, path: str, data: Dict[str, Any]) -> Dict[str, Any]:
        data["env_idx"] = self.env_id
        res = requests.post(
            f"{self.env_server_base}/{path}",
            json=data,
            timeout=self.timeout,
        )
        assert res.status_code == 200
        return res.json()

    def _get(self, path: str) -> Dict[str, Any]:
        res = requests.get(
            f"{self.env_server_base}/{path}?env_idx={self.env_id}",
            timeout=self.timeout,
        )
        assert res.status_code == 200
        return res.json()

    def observe(self) -> Dict[str, Any]:
        question = self._get("observation")
        return question

    def step(self, action: str) -> StepOutput:
        # action is the original output of llm
        # print(f"Action: {action}")
        try:
            action = self.adapter_cls.action_parser(action, self.action_format)
            print(f"Action: {action}")
        except Exception as e:
            print(e, action)
            print(f"Invalid Action: {action}")
            return StepOutput(
                state="Invalid Action.\n\n" + self.observe(), reward=0.0, done=False
            )
        response = self._post("step", {"action": action})
        # print(response)
        return StepOutput(
            state=response["observation"],
            reward=response["reward"],
            done=response["done"],
        )

    def reset(self, id: int) -> Dict[str, Any]:
        self.id = self.test_data_start_index + id
        # actual_id = self.test_data_start_index + id
        response = self._post("reset", {"id": self.id})
        return response
    
    def close(self):
        response = self._post("close", {})
        return response

class SearchQATask(BaseTask):
    env_client_cls = SearchQAEnvClient
    env_name = "SearchQA"

    def __init__(
        self,
        client_args: Mapping[str, Any] | Mapping[str, Any],
        n_clients: int,
        *args,
        **kwargs,
    ):
        super().__init__(client_args, n_clients, *args, **kwargs)
