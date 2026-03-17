from typing import Any, Mapping, Dict, List, Optional

import requests
import json
import re
from requests.exceptions import RequestException
from agentenv.controller import BaseEnvClient, BaseTask, BaseAdapter
from agentenv.controller.types import ConversationMessage, StepOutput, APIConversationMessage
from agentenv.controller.agent import APIAgent

import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "")

SEARCH_QA_INSTRUCTION = """
Interact with a search engine to solve complex information-seeking tasks. You are an intelligent agent and your target is to perform search actions to gather information and provide a final answer. At the beginning of your interactions, you will be given a target question. For each turn, you will be given an observation (either the initial question or the results of a previous search).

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
- <search>{"intent":"<INTENT>","slots":{...}}</search>: Use this to launch a search action.
- <answer>response</answer>: Use this only when you have gathered sufficient information to fulfill the task. This action terminates the interaction.

When you decide to search, you MUST output exactly ONE structured search action.
Do NOT output a raw natural-language query.
Action format (strict):
<search>{"intent":"<INTENT>","slots":{...}}</search>

You must choose INTENT from the list below. For each INTENT, you MUST provide the required slots and follow the definition.

========================
INTENTS
========================

1) IDENTITY
Definition:
- Find what X refers to (basic identity/definition), especially when X is an entity mention.
Use when:
- You need a short definition or the canonical page/topic for X.
Required slots:
- X: the mention string (e.g., a person / title / place name)
Slots schema:
{"X":"<mention>"}

2) DISAMBIGUATE
Definition:
- Resolve ambiguity when X can refer to multiple entities (same name).
Use when:
- X is ambiguous (e.g., multiple films/books/people share the same name).
Required slots:
- X: ambiguous mention
- type_hint: one coarse type label to narrow meaning
Optional slots:
- time_hint: a year or time clue if known (e.g., "1958", "19th century")
type_hint allowed values (choose ONE):
- person | film | book | novel | song | album | city | country | organization | event | other
Slots schema:
{"X":"<mention>","type_hint":"<type>","time_hint":"<optional>"}

3) ALIAS
Definition:
- Retrieve alternative names / spellings / abbreviations / original-language names of X.
Use when:
- You suspect retrieval fails due to different naming (alias, acronym, translated name).
Required slots:
- X: entity mention
Slots schema:
{"X":"<mention>"}

4) TYPEOF
Definition:
- Determine the coarse type/category of X (what kind of thing it is).
Use when:
- You need to confirm whether X is a person/film/book/etc before asking more specific questions.
Required slots:
- X: mention
Slots schema:
{"X":"<mention>"}

5) ATTR
Definition:
- Retrieve a single attribute a of entity X (one-hop fact about X).
Use when:
- You need properties like nationality, birth date, occupation, genre, release year, etc.
Required slots:
- X: entity mention (should already be disambiguated if ambiguous)
- a: attribute name (single attribute)
Examples of a:
- nationality | citizenship | birth_date | birthplace | occupation | release_year | language | country
Slots schema:
{"X":"<entity>","a":"<attribute_name>"}

6) REL_OUT
Definition:
- Retrieve one outgoing relation r from head entity X to some tail entity Y.
(“From X, find the related Y”.)
Use when:
- Questions like “director of [film]”, “author of [book]”, “capital of [country]”.
Required slots:
- X: head entity mention
- r: relation name
Examples of r:
- directed_by | written_by | author | produced_by | starring | capital_of | located_in | part_of
Slots schema:
{"X":"<entity>","r":"<relation_name>"}

7) REL_IN
Definition:
- Retrieve one incoming relation r pointing to X from some head entity Y.
(“Find Y such that Y --r--> X”.)
Use when:
- Questions like “films directed by [person]”, “books written by [author]”.
Required slots:
- X: tail entity mention
- r: relation name
Examples of r:
- directed_by | written_by | born_in | headquartered_in
Slots schema:
{"X":"<entity>","r":"<relation_name>"}

========================
EVIDENCE-GROUNDED RULES
========================
Evidence-grounded reasoning:
- You MUST base every factual statement/reasoning ONLY on content explicitly present in the retrieved <information>.
- Do NOT use outside knowledge or common sense to fill gaps. Do NOT hallucinate anything as evidence.
- If the retrieved <information> does not explicitly contain the needed fact, you should change your searching strategy and issue another <search>.
- If evidence is insufficient to answer, DO NOT guess. In this case, response with <answer>insufficient evidence</answer> under `Action:`.

========================
GLOBAL RULES
========================
A) Output exactly ONE search action at a time with JSON (intent + slots) wrapped in <search>...</search>. No extra keys.
B) Search intent must be one of [IDENTITY, DISAMBIGUATE, ALIAS, TYPEOF, ATTR, REL_OUT, REL_IN].
C) Never hardcode example entities in the schema itself; only fill slots for the current task.
D) After issuing <search> ... STOP and wait for <information> results.
E) Do not generate <information> yourself.
F) If you still need more information, issue another <search> under `Action:`.
G) Perform evidence-grounded reasoning according to the evidence-grounded rules.
H) Only when you are confident that you have enough information should you provide the final answer using:
<answer>...</answer> under `Action:`.
H) Your output format must strictly formatted as:
Thought:
[your thoughts]
Action:
<search>{"intent":"<INTENT>","slots":{...}}</search>
or
<answer>...</answer>
"""

QUERY_GENERATION_INSTRUCTION = """
You are QueryWriter, a query generation module for Wikipedia dense retrieval.
Input: 
    - Context: the question that the user is trying to answer as context information.
    - Search action: the search intent of the user, which is one JSON object with fields: intent (string) and slots (object).
    
Output: exactly ONE line of text: the retrieval query string. The output query string should be wrapped in <query>...</query>.

Goal:
Generate a short, high-recall, Wikipedia-friendly query that will retrieve relevant chunks for the requested intent. 

General rules:
1) Always include the main entity mention X verbatim (slots.X).
2) Prefer Wikipedia-style phrasing:
   - For films/books: include year if provided; include words like "film", "novel", "book" when type is known.
3) If intent is DISAMBIGUATE, generate a query that helps locate the correct canonical entity page, using type_hint/time_hint rewritten as a natural keyword.
4) If intent is ATTR, include the attribute name a as a keyword, but do NOT add extra attributes.
5) If intent is REL_OUT, include the relation r rewritten as a natural keyword (see mapping below).
6) If intent is REL_IN, include the relation r rewritten as a natural keyword plus a plural hint (e.g., "films directed by X").
7) Never hallucinate new entities. Use only slot values + fixed relation keywords.
8) The output query string should be wrapped in <query>...</query>.

Relation keyword mapping examples (r -> query keyword):
- directed_by -> director
- written_by -> author
- author -> author
- produced_by -> producer
- starring -> cast
- capital_of -> capital
- located_in -> location
- part_of -> part of
- headquartered_in -> headquarters
- founded_by -> founder
- ...

Return only the final query string wrapped in <query>...</query>.
"""

class SearchQAActionEnvClient(BaseEnvClient):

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
        self.question = ""
        assert self.test_data_start_index in [130881, 29190] , "test_data_start_index must be 130881 or 29190"

        self.api_agent = APIAgent(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_API_BASE,
            model=OPENAI_MODEL_NAME,
            temperature=0.,
            max_tokens=512,
        )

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
        observation = self._get("observation")
        if "Question: " in observation:
            self.question = observation.split("Question: ")[-1].strip()
        return observation
    
    def _search_intent_to_query(self, search_action: str, context: str) -> str:
        # calling llm to transform the search intent and slots into a query.
        conversation = [
            APIConversationMessage({
                "role": "system",
                "content": QUERY_GENERATION_INSTRUCTION,
                "reasoning_content": None
            }),
            APIConversationMessage({
                "role": "assistant",
                "content": "Ok.",
                "reasoning_content": None
            }),
            APIConversationMessage({
                "role": "user",
                "content": f"Context: {context}\n\nSearch action: {search_action}",
                "reasoning_content": None
            }),
        ]
        retry_times = 0
        print("Generating query...")
        while retry_times < 3:
            
            response, _ = self.api_agent.generate(conversation, temperature=0.)
            if ("<query>" not in response) or ("</query>" not in response):
                retry_times += 1
                conversation.append(APIConversationMessage({
                    "role": "user",
                    "content": "The output query string should be wrapped in <query>...</query>. Please try again.",
                    "reasoning_content": None
                }))
                continue
            query = response.split("<query>")[1].split("</query>")[0].strip()
            return query
        return search_action
    
    def _search_action_format_checking(self, search_action: str):
        # checking if the search action is formatted correctly.
        if "</search>" not in search_action:
            return False, "Invalid search action format. Please use <search>...</search> to wrap the search action."
        
        content = search_action.split("<search>")[1].split("</search>")[0].strip()
        
        # Use regex to extract intent value
        intent_pattern = r'"intent"\s*:\s*"([^"]+)"'
        match = re.search(intent_pattern, content)
        if not match:
            return False, "Invalid search action format. The wrapped part must contain `intent` field with format `\"intent\": \"<INTENT>\"`."
        
        intent = match.group(1).strip('"').strip("'").lower()
        print("Extracted intent:", intent.upper())
        if intent not in ["identity", "disambiguate", "alias", "typeof", "attr", "rel_out", "rel_in"]:
            return False, "Invalid search action format. The intent must be one of [IDENTITY, DISAMBIGUATE, ALIAS, TYPEOF, ATTR, REL_OUT, REL_IN]."
        return True, content

    def step(self, action: str) -> StepOutput:
        # action is the original output of llm
        # print(f"Action: {action}")
        try:
            action = self.adapter_cls.action_parser(action, self.action_format)
            print(f"---\nAction: {action}\n---")
            if action.startswith("<search>"):
                # parse the search intent and slots, transform into a query.
                is_valid, content = self._search_action_format_checking(action)
                if not is_valid:
                    return StepOutput(
                        state=f"{content}\n\n" + self.observe(), reward=0.0, done=False
                    )
                query = self._search_intent_to_query(search_action=content, context=self.question)
                print(f"Transformed Query: {query}")
                psedo_action = f"<search>{query}</search>"
                # print(f"Psedo Action: {psedo_action}")
                action = psedo_action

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

class SearchQAActionTask(BaseTask):
    env_client_cls = SearchQAActionEnvClient
    env_name = "SearchQAAction"

    def __init__(
        self,
        client_args: Mapping[str, Any] | Mapping[str, Any],
        n_clients: int,
        *args,
        **kwargs,
    ):
        super().__init__(client_args, n_clients, *args, **kwargs)
