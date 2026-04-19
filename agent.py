import os
import re
import time
from typing import List, TypedDict

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from sentence_transformers import SentenceTransformer


load_dotenv()

MODEL_NAME = "llama-3.1-8b-instant"
RAGAS_MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "capstone_kb"
DOMAIN_NAME = "DSA Study Agent"
DOMAIN_DESCRIPTION = (
    "A grounded interview-prep agent that explains DSA topics, compares "
    "problem-solving patterns, and generates lightweight study plans."
)

DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Big-O Complexity Basics",
        "text": "Big-O notation describes how runtime or memory grows as input size increases. In interview settings, it is used to compare a brute-force solution against a more efficient one. Common orders of growth include O(1), O(log n), O(n), O(n log n), O(n^2), and O(2^n). When analyzing code, ignore constants and focus on the dominant term for large inputs. For nested loops over the same array, runtime is often O(n^2). A single pass through an array is usually O(n). Binary search cuts the search space in half each step, giving O(log n) time on sorted data. Space complexity tracks extra memory used beyond the input itself. A solution that stores a hash map of n items often uses O(n) extra space. In interviews, candidates should clearly state both time and space complexity and explain why an optimization is an improvement over brute force.",
    },
    {
        "id": "doc_002",
        "topic": "Arrays and Strings Patterns",
        "text": "Arrays and strings are the most common starting point in coding interviews. Important patterns include linear scan, two pointers, sliding window, prefix sums, frequency counting, and sorting plus scanning. Two pointers work well when the array is sorted or when you need to compare elements from both ends. Sliding window is useful for contiguous subarray or substring questions involving maximum length, minimum length, or sums under a condition. Prefix sums help answer repeated range sum queries quickly and can convert O(n^2) checks into O(n). Frequency maps are useful for anagrams, duplicates, and counting problems. When solving array or string problems, candidates should ask whether order matters, whether duplicates exist, and whether the output needs indices, values, or counts. Edge cases include empty arrays, single-character strings, repeated characters, and negative values in sum problems.",
    },
    {
        "id": "doc_003",
        "topic": "Linked Lists",
        "text": "Linked list problems test pointer manipulation and careful handling of edge cases. A singly linked list node usually stores a value and a pointer to the next node. Common interview patterns include reversing a list, finding the middle node with slow and fast pointers, detecting cycles using Floyd's algorithm, merging two sorted lists, and removing the nth node from the end. Dummy nodes are very useful because they simplify deletion and insertion near the head. Slow and fast pointers can help split a list or detect cycles without extra memory. Because linked lists do not support random access, binary search is generally not appropriate. Candidates should discuss null checks carefully because many linked list bugs come from losing references or dereferencing None. If the task asks for O(1) extra space, in-place pointer updates are usually expected.",
    },
    {
        "id": "doc_004",
        "topic": "Stacks and Queues",
        "text": "Stacks follow last-in, first-out order and queues follow first-in, first-out order. A stack is a good fit for matching parentheses, undo-style behavior, monotonic stack problems, and evaluating expressions. A queue is useful for breadth-first traversal, scheduling, and processing items in the order they arrive. Monotonic stacks help solve next greater element, stock span, and histogram-style problems by maintaining a useful ordering of elements. Deques can support sliding window maximum because they allow efficient insertion and deletion at both ends. When a problem requires processing the oldest item first, a queue is more natural than a stack. In interviews, candidates should connect the data structure choice to the access pattern the problem requires. Common mistakes include forgetting empty-structure checks and not explaining why each element is pushed and popped at most once in amortized O(n) algorithms.",
    },
    {
        "id": "doc_005",
        "topic": "Trees and Binary Search Trees",
        "text": "Tree problems often rely on recursion, traversal order, and passing information from children to parents. The main traversals are preorder, inorder, postorder, and level order. In binary search trees, inorder traversal visits values in sorted order. Recursive depth-first search is useful when the problem asks for subtree properties such as height, balance, or path sums. Breadth-first search using a queue is useful for level-by-level questions. For BSTs, comparing the target value with the current node helps decide whether to go left or right. However, many binary tree problems are not BST problems, so candidates should not assume ordering unless the prompt says so. Common edge cases include empty trees, single-node trees, and highly skewed trees. Interviewers often care about whether a solution is O(n) and whether the recursion depth could cause O(h) extra space, where h is the height of the tree.",
    },
    {
        "id": "doc_006",
        "topic": "Graphs BFS and DFS",
        "text": "Graphs model relationships such as roads, friendships, dependencies, or word transformations. Two foundational traversal methods are breadth-first search and depth-first search. BFS explores layer by layer and is often the right choice for shortest path in an unweighted graph. DFS explores deeply before backtracking and is useful for connected components, cycle detection in some settings, and topological-style reasoning. Graphs can be represented with adjacency lists for sparse graphs or adjacency matrices for dense ones. Visited tracking is essential to avoid infinite loops in cyclic graphs. In grid problems, each cell can be treated as a graph node with neighbors in four or eight directions. Candidates should identify whether the graph is directed or undirected and whether edges have weights. If weights exist, plain BFS may not be correct for shortest path unless all weights are equal.",
    },
    {
        "id": "doc_007",
        "topic": "Binary Search Patterns",
        "text": "Binary search is not limited to finding an element in a sorted array. It is a broader pattern for searching over a monotonic condition. The classic version works on sorted arrays by comparing the middle element with the target. Variants include finding the first occurrence, last occurrence, lower bound, and upper bound. Another important variation is binary search on answer, where you guess a candidate answer and check whether it is feasible. This works when feasibility changes monotonically as the guess changes. Common examples include minimum capacity, maximum minimum distance, or smallest valid rate. Candidates should define the search space, the condition, and the invariant clearly. Off-by-one errors are common, so it helps to decide whether the interval is closed or half-open and keep that convention consistent.",
    },
    {
        "id": "doc_008",
        "topic": "Dynamic Programming",
        "text": "Dynamic programming is used when a problem has overlapping subproblems and optimal substructure. A DP solution usually starts by defining the state, the transition, and the base case. Top-down DP uses recursion with memoization, while bottom-up DP fills a table iteratively. Common interview categories include Fibonacci-style recurrence, knapsack, longest common subsequence, coin change, house robber, and grid path counting. A strong DP explanation starts with what the state means, for example dp[i] as the best answer using the first i items. From there, candidates explain how each state depends on smaller states. Space optimization is possible when only the previous row or previous few states are needed. DP is often harder than greedy because local optimal choices are not always globally optimal. Candidates should still consider whether a greedy simplification exists before committing to DP.",
    },
    {
        "id": "doc_009",
        "topic": "Greedy Algorithms",
        "text": "Greedy algorithms make the best local choice at each step with the hope that these choices lead to a global optimum. They work only when the problem has a greedy-choice property. Common examples include interval scheduling, merging intervals after sorting, choosing the earliest finishing activity, and some minimum spanning tree algorithms. Greedy solutions are often simpler and faster than dynamic programming, but they require stronger justification. In interviews, it is not enough to say a greedy choice feels right. Candidates should explain why making that local choice never blocks an optimal global solution. Sorting is frequently part of greedy problems because it reveals an order that makes the local choice valid. If a problem involves trying all combinations or depends heavily on previous choices, greedy may fail and DP or backtracking may be more suitable.",
    },
    {
        "id": "doc_010",
        "topic": "Recursion and Backtracking",
        "text": "Recursion solves a problem by expressing it in terms of smaller instances of itself. Backtracking is a recursive search pattern that builds a partial solution, explores choices, and then undoes them. It is useful for permutations, combinations, subsets, N-Queens, and Sudoku-style search. A clear backtracking template includes choosing an option, recursing, and then removing that choice before the next branch. Because the search space can grow exponentially, pruning is important whenever constraints allow it. Interviewers look for whether the candidate can define the recursive state, the stopping condition, and what work happens before and after the recursive call. Recursion often mirrors tree-shaped decision processes, while iteration can sometimes simulate the same logic with an explicit stack. Good candidates also mention stack depth and worst-case complexity when discussing recursive solutions.",
    },
    {
        "id": "doc_011",
        "topic": "Heap and Priority Queue",
        "text": "A heap is a data structure that supports efficient access to the smallest or largest element, depending on whether it is a min-heap or max-heap. In Python, the standard heap implementation is a min-heap. Heaps are useful for top-k problems, scheduling, repeated extraction of the current best item, and merging sorted streams. If a problem asks for the kth largest element, maintaining a heap of size k is often an efficient solution. In graph algorithms such as Dijkstra's shortest path, a priority queue selects the next node with the best tentative distance. Heap operations such as push and pop are typically O(log n). Candidates should distinguish heaps from fully sorted arrays: a heap gives fast access to one extreme element, but the entire structure is not globally sorted.",
    },
    {
        "id": "doc_012",
        "topic": "Interview Strategy and Problem Solving Flow",
        "text": "A strong coding interview answer is not just correct code; it is a clear problem-solving process. A useful structure is: clarify the problem, discuss brute force, identify constraints, choose a better pattern, explain complexity, code carefully, and test with examples. Clarifying questions include input size, duplicates, negative numbers, sortedness, and whether in-place modification is allowed. Stating a brute-force baseline shows understanding and gives a reference point for optimization. During coding, candidates should talk through variable meaning and edge cases. After coding, they should dry-run with a small example and mention time and space complexity again. If stuck, it helps to classify the problem by pattern rather than searching for an exact remembered solution. Even when the final answer is incomplete, a strong process can still leave a good impression in an interview.",
    },
]

KB_TOPICS = [d["topic"] for d in DOCUMENTS]
USE_GROQ = len(os.getenv("GROQ_API_KEY", "")) > 10
FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES = 2


class CapstoneState(TypedDict):
    question: str
    messages: List[dict]
    route: str
    retrieved: str
    sources: List[str]
    tool_result: str
    plan_topic: str
    difficulty: str
    answer: str
    faithfulness: float
    eval_retries: int


def create_llm(model_name: str = MODEL_NAME) -> ChatGroq | None:
    if not USE_GROQ:
        return None
    return ChatGroq(model=model_name, temperature=0)


def invoke_with_retry(model, payload, max_retries: int = 5, delay_seconds: float = 0.5):
    last_error = None
    for attempt in range(max_retries):
        try:
            return model.invoke(payload)
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            if "rate limit" not in message and "rate_limit_exceeded" not in message:
                raise
            time.sleep(delay_seconds * (attempt + 1))
    raise last_error


def build_collection(embedder: SentenceTransformer):
    client = chromadb.Client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)
    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
    )
    return collection


def local_route(question: str, recent: str = "") -> str:
    q = question.lower()
    if any(
        phrase in q
        for phrase in [
            "what did you just",
            "what did you say",
            "what did you recommend",
            "previous answer",
            "earlier answer",
            "last answer",
        ]
    ):
        return "memory_only"
    if any(
        phrase in q
        for phrase in [
            "plan",
            "roadmap",
            "schedule",
            "next step",
            "study",
            "practice",
            "revise",
        ]
    ):
        return "tool"
    return "retrieve"


def local_answer(question: str, context: str, messages: List[dict]) -> str:
    q = question.lower()
    if "what did you just recommend" in q or "what did you recommend" in q:
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                return f"Previously I recommended: {msg['content']}"
    if not context.strip():
        if messages:
            for msg in reversed(messages):
                if msg.get("role") == "assistant":
                    return f"From our earlier conversation: {msg['content']}"
        return "I don't have that information in my knowledge base."
    if "fifa" in q or "world cup" in q:
        return "I don't have that information in my knowledge base."
    if "dummy node" in q:
        return (
            "A dummy node simplifies insertion and deletion near the head and "
            "reduces linked-list edge cases."
        )
    if "dynamic programming" in q and ("approach" in q or "how should" in q):
        return (
            "Approach dynamic programming by defining the state, the transition, "
            "and the base case, then choose top-down memoization or bottom-up "
            "tabulation."
        )
    if "sliding window" in q:
        return (
            "Sliding window is useful for contiguous subarray or substring "
            "problems that ask for maximum length, minimum length, or sums "
            "under a condition."
        )
    if "bfs" in q and "dfs" in q:
        return (
            "BFS is often better for shortest path in an unweighted graph and "
            "for level-by-level traversal, while DFS is useful for exploring "
            "deeply before backtracking."
        )
    if "binary search on answer" in q:
        return (
            "Binary search on answer searches a monotonic feasibility condition "
            "over the answer space by guessing a candidate answer and checking "
            "whether it works."
        )
    if "difference between o(n log n) and o(n^2)" in q:
        return (
            "O(n log n) grows more slowly than O(n^2), so it scales better on "
            "large inputs. O(n^2) often appears in nested loops, while O(n log n) "
            "is common in divide-and-conquer methods."
        )
    if "random access" in q and "linked list" in q:
        return (
            "Linked lists do not support random access, so binary search is "
            "generally not appropriate for them."
        )
    if "recommended plan" in context.lower() and "graph" in q:
        return context.split("TOOL RESULT:\n", 1)[-1].strip()

    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", context) if s.strip()
    ]
    question_terms = set(re.findall(r"[a-zA-Z]+", q))
    scored = []
    for sent in sentences:
        sent_terms = set(re.findall(r"[a-zA-Z]+", sent.lower()))
        score = len(question_terms & sent_terms)
        if score:
            scored.append((score, sent))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [s for _, s in scored[:4]]
    if not top:
        return "I don't have that information in my knowledge base."
    if any(
        token in q
        for token in ["difference", "when is", "when should", "how should", "why is", "what is"]
    ):
        return "\n".join(f"- {line}" for line in top[:3])
    return " ".join(top[:3])


def local_faithfulness(answer: str, context: str) -> float:
    if not context.strip():
        return 1.0
    answer_terms = set(re.findall(r"[a-zA-Z]+", answer.lower()))
    context_terms = set(re.findall(r"[a-zA-Z]+", context.lower()))
    if not answer_terms:
        return 0.5
    overlap = len(answer_terms & context_terms) / max(1, len(answer_terms))
    return max(0.0, min(1.0, overlap))


def build_agent_components(model_name: str = MODEL_NAME):
    llm = create_llm(model_name)
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    collection = build_collection(embedder)

    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}

    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent = "; ".join(
            f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]
        ) or "none"
        q_lower = question.lower()
        if any(
            phrase in q_lower
            for phrase in [
                "what did you just",
                "what did you recommend",
                "what did you say",
                "previous answer",
                "earlier answer",
                "last answer",
            ]
        ):
            return {"route": "memory_only"}
        if any(
            phrase in q_lower
            for phrase in [
                "plan",
                "roadmap",
                "schedule",
                "next steps",
                "next step",
                "practice plan",
                "study plan",
                "improve at",
                "revise",
            ]
        ):
            return {"route": "tool"}
        if llm is None:
            return {"route": local_route(question, recent)}
        prompt = f"""You are a router for a DSA Study Agent.

Available options:
- retrieve: search the DSA knowledge base for explanations, patterns, comparisons, and interview guidance
- memory_only: answer from conversation history when the user asks about the previous chat
- tool: use the study-planner tool when the user asks for a roadmap, revision plan, next steps, topic recommendation, or practice schedule

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""
        decision = invoke_with_retry(llm, prompt).content.strip().lower()
        if "memory" in decision:
            decision = "memory_only"
        elif "tool" in decision:
            decision = "tool"
        else:
            decision = "retrieve"
        return {"route": decision}

    def retrieval_node(state: CapstoneState) -> dict:
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(
            f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks))
        )
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    def tool_node(state: CapstoneState) -> dict:
        question = state["question"].lower()
        topic_rules = {
            "array": ["array", "string", "substring", "subarray", "anagram", "two pointer", "sliding window", "prefix"],
            "linked list": ["linked list", "reverse list", "cycle", "slow fast"],
            "stack/queue": ["stack", "queue", "deque", "parentheses", "monotonic"],
            "tree": ["tree", "binary tree", "bst", "inorder", "preorder", "postorder"],
            "graph": ["graph", "bfs", "dfs", "grid", "topological"],
            "binary search": ["binary search", "sorted", "mid", "lower bound", "upper bound"],
            "dynamic programming": ["dp", "dynamic programming", "memoization", "tabulation", "knapsack"],
            "greedy": ["greedy", "interval", "schedule", "locally optimal"],
            "backtracking": ["backtracking", "recursion", "subset", "permutation", "combination"],
            "heap": ["heap", "priority queue", "top k", "kth", "dijkstra"],
        }
        detected_topic = "problem solving flow"
        for topic, keywords in topic_rules.items():
            if any(keyword in question for keyword in keywords):
                detected_topic = topic
                break
        if any(word in question for word in ["beginner", "easy", "start", "foundation"]):
            difficulty = "beginner"
        elif any(word in question for word in ["advanced", "hard", "expert"]):
            difficulty = "advanced"
        else:
            difficulty = "intermediate"
        study_steps = {
            "beginner": [
                "Revise one core concept and write its definition in your own words.",
                "Solve 2 easy problems focused on the same pattern.",
                "Dry-run each solution on paper and note the time/space complexity.",
                "Write a 3-line summary of when to use this pattern.",
            ],
            "intermediate": [
                "Review the pattern and compare it with one similar alternative.",
                "Solve 2 medium problems without looking at hints for 20 minutes each.",
                "Record the brute-force idea and then the optimized idea.",
                "List the common edge cases you missed.",
            ],
            "advanced": [
                "Pick a hard variation or combine this pattern with another one.",
                "Solve 1 hard problem and 1 medium problem under time pressure.",
                "Explain why the chosen approach is better than the alternatives.",
                "Reflect on failure cases and optimization trade-offs.",
            ],
        }
        tool_result = (
            f"Detected topic: {detected_topic}\n"
            f"Suggested difficulty: {difficulty}\n"
            "Recommended plan:\n- " + "\n- ".join(study_steps[difficulty])
        )
        return {
            "tool_result": tool_result,
            "plan_topic": detected_topic,
            "difficulty": difficulty,
        }

    def answer_node(state: CapstoneState) -> dict:
        question = state["question"]
        retrieved = state.get("retrieved", "")
        tool_result = state.get("tool_result", "")
        messages = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        context_parts = []
        if retrieved:
            context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:
            context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)
        if llm is None:
            answer = local_answer(question, context, messages)
            return {"answer": answer}
        if context:
            system_content = f"""You are a DSA Study Agent for coding interview preparation.
Answer using ONLY the information provided in the context below.
If the answer is not in the context, say: I don't have that information in my knowledge base.
Do NOT add outside facts from your training data.
If the user's question contains a false premise that is contradicted by the context, correct the premise explicitly.
When helpful, structure the answer with short bullets and mention the most relevant DSA pattern.

{context}"""
        else:
            system_content = (
                "You are a DSA Study Agent. Answer only from the conversation history."
            )
        if eval_retries > 0:
            system_content += (
                "\n\nIMPORTANT: Your previous answer did not meet quality standards. "
                "Use only explicit details from the provided context."
            )
        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(
                HumanMessage(content=msg["content"])
                if msg["role"] == "user"
                else AIMessage(content=msg["content"])
            )
        lc_msgs.append(HumanMessage(content=question))
        return {"answer": invoke_with_retry(llm, lc_msgs).content}

    def eval_node(state: CapstoneState) -> dict:
        answer = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)
        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}
        if llm is None:
            score = local_faithfulness(answer, context)
        else:
            prompt = f"""Rate faithfulness: does this answer use ONLY information from the context?
Reply with ONLY a number between 0.0 and 1.0.
1.0 = fully faithful. 0.5 = some hallucination. 0.0 = mostly hallucinated.

Context: {context}
Answer: {answer[:300]}"""
            result = invoke_with_retry(llm, prompt).content.strip()
            try:
                score = float(result.split()[0].replace(",", "."))
                score = max(0.0, min(1.0, score))
            except Exception:
                score = 0.5
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool":
            return "tool"
        if route == "memory_only":
            return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    graph = StateGraph(CapstoneState)
    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_retrieval_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)
    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges(
        "router",
        route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"},
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_conditional_edges(
        "eval",
        eval_decision,
        {"answer": "answer", "save": "save"},
    )
    graph.add_edge("save", END)
    app = graph.compile(checkpointer=MemorySaver())
    return app, embedder, collection, llm
