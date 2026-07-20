from app.agents.state import AgentState
from app.gateway.client import get_langchain_llm
import logfire

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = get_langchain_llm(feature="planner")


DOMAIN_KEYWORDS = (
    "kubernetes",
    "k8s",
    "pod",
    "pods",
    "deployment",
    "deployments",
    "replicaset",
    "statefulset",
    "daemonset",
    "service",
    "ingress",
    "helm",
    "operator",
    "autoscale",
    "autoscaling",
    "hpa",
    "vpa",
    "kubectl",
    "container",
    "containers",
    "intel",
    "cpu",
    "cpus",
    "fpga",
    "fpgas",
    "sriov",
    "sr-iov",
    "nic",
    "nics",
    "network",
    "networking",
    "vlan",
    "vlans",
    "bgp",
    "sdn",
    "routing",
)

CONVERSATIONAL_KEYWORDS = (
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "bye",
    "goodbye",
)

MEMORY_REFERENCE_KEYWORDS = (
    "last question",
    "previous question",
    "what did i ask",
    "what was my question",
    "what was my last",
    "what did we discuss",
    "what were we discussing",
    "summarize our conversation",
    "recap",
    "conversation history",
    "earlier",
    "before",
)

OFF_TOPIC_RESPONSE = (
    "I'm an Enterprise IT Assistant focused on Kubernetes, Intel hardware, "
    "and networking. I can't help with that — but ask me anything technical!"
)


def _is_domain_query(message: str) -> bool:
    text = message.lower()
    return any(keyword in text for keyword in DOMAIN_KEYWORDS)


def _is_conversational_query(message: str) -> bool:
    text = message.lower().strip()
    return text in CONVERSATIONAL_KEYWORDS


def _is_memory_reference_query(message: str) -> bool:
    text = message.lower().strip()
    return any(keyword in text for keyword in MEMORY_REFERENCE_KEYWORDS)


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    if _is_conversational_query(user_message) or _is_memory_reference_query(user_message):
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    if not _is_domain_query(user_message):
        return {
            "current_query": "OFF_TOPIC",
            "final_answer": OFF_TOPIC_RESPONSE,
            "documents": [],
            "status": "Blocked by domain planner.",
            "plan": ["Intent: Off-topic", "Retrieval: Skipped"]
        }
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.
    
    Output ONLY one line:
    - CONVERSATIONAL
    - or a concise search query about Kubernetes, Intel hardware, or enterprise networking.
    """
    
    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")
    
    if decision == "CONVERSATIONAL" or "CONVERSATIONAL" in decision:
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    if not _is_domain_query(decision):
        return {
            "current_query": "OFF_TOPIC",
            "final_answer": OFF_TOPIC_RESPONSE,
            "documents": [],
            "status": "Blocked by domain planner.",
            "plan": ["Intent: Off-topic", "Retrieval: Skipped"]
        }
    
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }
