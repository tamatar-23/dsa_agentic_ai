# DSA Study Agent

## Problem Statement
Preparing for coding interviews often involves navigating a vast landscape of Data Structures and Algorithms. Generic language models frequently suffer from hallucinations, providing incorrect complexity analysis or irrelevant problem-solving patterns. Furthermore, students often lack a direct bridge between a conceptual question and a structured practice plan, leading to fragmented study sessions and lack of focus on interview-specific requirements.

## Solution and Features
The DSA Study Agent provides a grounded, interview-focused solution through the following core features:

### Retrieval Augmented Generation
The system uses ChromaDB to store and retrieve information from a specialized knowledge base containing detailed documents on various DSA topics. This ensures that the agent provides accurate and context-specific information.

### State Management and Memory
Built with LangGraph, the agent maintains a state machine that handles conversation memory across multiple turns. It uses a MemorySaver checkpointer to persist chat history within a session.

### Intelligent Routing
A dedicated router node analyzes user queries to determine whether to retrieve information from the knowledge base, answer from conversation memory, or trigger a specialized study planning tool.

### Self Reflection and Evaluation
The agent includes a self-reflection loop that evaluates the faithfulness of its own answers. If an answer is found to be inconsistent with the retrieved context, the system automatically retries the generation process to improve quality.

### Personalized Study Planner
A specialized tool maps user questions to specific topics and difficulty levels (Beginner, Intermediate, Advanced) to suggest actionable next steps for practice.

## Tech Stack
- Main Framework: LangGraph and LangChain
- Vector Database: ChromaDB
- Large Language Models: Groq (Llama-3.1-8b-instant)
- Embeddings: SentenceTransformers (all-MiniLM-L6-v2)
- User Interface: Streamlit
- Evaluation: Ragas and custom faithfulness scoring

## Unique Points
- Reliability: The self-reflection node minimizes hallucinations by cross-checking generations against the knowledge base.
- Contextual Awareness: The agent understands previous recommendations and can provide follow-up guidance on specific DSA patterns.
- Hybrid Logic: Combines deterministic keyword-based routing with LLM-based decision making for higher efficiency.
- Quantified Quality: Includes built-in RAGAS evaluation to provide measurable benchmarks for faithfulness and relevance.

## Future Improvements
- Multi-modal Support: Enabling the agent to analyze code images and handwritten whiteboard diagrams.
- Third-party Integration: Directly linking suggested practice steps to platforms like LeetCode or GeeksforGeeks.
- Expanded Knowledge Base: Incorporating advanced topics like System Design, Object Oriented Design, and competitive programming techniques.
- Collaborative Learning: Implementing shared session IDs for peer-to-peer study sessions.

## Knowledge Base Topics
The agent is specialized in various core DSA topics including:
- Big-O Complexity Basics
- Arrays and Strings Patterns
- Linked Lists
- Stacks and Queues
- Trees and Binary Search Trees
- Graphs (BFS and DFS)
- Binary Search Patterns
- Dynamic Programming
- Greedy Algorithms
- Recursion and Backtracking
- Heap and Priority Queues
- Interview Strategy and Problem Solving Flow

## Installation

### Prerequisites
- Python 3.10 or higher
- A Groq API Key

### Setup Instructions
1. Clone the repository and navigate to the project directory.
2. Install the required dependencies using the following command:
   pip install -r requirements.txt
3. Create a .env file in the root directory and add your API key:
   GROQ_API_KEY=your_api_key_here

## Usage

### Running the Web Interface
To start the interactive chat dashboard, run:
python -m streamlit run capstone_streamlit.py

### Running the Notebook
For detailed experimentation and evaluation results, refer to the provided Jupyter notebook:
day13_capstone.ipynb

## Performance Verification
The system has been validated against a test suite of 10 complex questions, including technical queries and adversarial (red-team) tests. It achieved a 100 percent pass rate on the evaluation metrics for faithfulness and relevance.
