import os
import json
import asyncio
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
)

load_dotenv()

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "C:\\Python311\\Scripts\\uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            "C:\\Users\\dell\\OneDrive\\Documents\\Desktop\\mcp-math-local-server\\main.py"
        ]
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://expense-tracker-mcp-23.fastmcp.app/mcp",
        "headers": {
            "Authorization": f"Bearer {os.getenv('EXPENSE_TRACKER_KEY')}"
        }
    },
    "manim-server": {
        "transport": "stdio",
        "command": "C:\\Python311\\python.exe",
        "args": [
            "C:\\Users\\dell\\OneDrive\\Documents\\Desktop\\manim-mcp-server\\src\\manim_server.py"
        ],
        "env": {
            "MANIM_EXECUTABLE": "C:\\Python311\\Scripts\\manim.exe"
        }
    }
}

SYSTEM_PROMPT = """
You have access to MCP tools.

Rules:
- Use tools whenever needed.
- Continue using tools until the task is completed.
- Never narrate tool execution.
- Never say things like:
  - Calling tool
  - Let me calculate
  - Fetching data
- Return only the final answer.
"""

st.set_page_config(
    page_title="MCP Chat",
    page_icon="🧰",
    layout="centered"
)

st.title("🧰 MCP Chat")

# Initialize Once

if "initialized" not in st.session_state:

    with st.spinner("Loading MCP Servers..."):

        client = MultiServerMCPClient(SERVERS)

        tools = asyncio.run(
            client.get_tools()
        )

        st.session_state.client = client
        st.session_state.tools = tools

        st.session_state.tool_by_name = {
            tool.name: tool
            for tool in tools
        }

        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )

        st.session_state.llm = llm
        st.session_state.llm_with_tools = (
            llm.bind_tools(tools)
        )

        st.session_state.history = [
            SystemMessage(content=SYSTEM_PROMPT)
        ]

        st.session_state.initialized = True

# Render History

for msg in st.session_state.history:

    if isinstance(msg, HumanMessage):

        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):

        # Hide intermediate tool-calling messages
        if getattr(msg, "tool_calls", None):
            continue

        with st.chat_message("assistant"):
            st.markdown(msg.content)

# User Input

user_text = st.chat_input(
    "Ask about math, expenses, or Manim..."
)

if user_text:

    st.session_state.history.append(
        HumanMessage(content=user_text)
    )

    try:

        max_iterations = 10

        for _ in range(max_iterations):

            response = asyncio.run(
                st.session_state.llm_with_tools.ainvoke(
                    st.session_state.history
                )
            )

            tool_calls = getattr(
                response,
                "tool_calls",
                None
            )

            # Final Response

            if not tool_calls:

                st.session_state.history.append(
                    AIMessage(
                        content=response.content
                        or "No response generated."
                    )
                )

                st.rerun()

            # Store Assistant Tool Call

            st.session_state.history.append(
                response
            )

            tool_messages = []

            # Execute Tools

            for tc in tool_calls:

                tool_name = tc["name"]
                tool_args = tc.get("args") or {}

                if isinstance(tool_args, str):

                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:
                        pass

                tool = st.session_state.tool_by_name.get(
                    tool_name
                )

                if tool is None:

                    tool_messages.append(
                        ToolMessage(
                            tool_call_id=tc["id"],
                            content=f"Tool not found: {tool_name}"
                        )
                    )

                    continue

                try:

                    result = asyncio.run(
                        tool.ainvoke(tool_args)
                    )

                    tool_messages.append(
                        ToolMessage(
                            tool_call_id=tc["id"],
                            content=json.dumps(
                                result,
                                default=str
                            )
                        )
                    )

                except Exception as e:

                    tool_messages.append(
                        ToolMessage(
                            tool_call_id=tc["id"],
                            content=f"Tool execution failed: {str(e)}"
                        )
                    )

            # Add Tool Results

            st.session_state.history.extend(
                tool_messages
            )

        # Safety fallback

        st.session_state.history.append(
            AIMessage(
                content="Maximum tool iterations reached."
            )
        )

        st.rerun()

    except Exception as e:

        st.error(
            f"Error: {str(e)}"
        )

# Sidebar

with st.sidebar:

    st.subheader("Connected MCP Servers")

    st.write("✅ Math MCP")
    st.write("✅ Expense Tracker MCP")
    st.write("✅ Manim MCP")

    st.divider()

    if st.button("Clear Chat"):

        st.session_state.history = [
            SystemMessage(content=SYSTEM_PROMPT)
        ]

        st.rerun()