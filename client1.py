import asyncio
import json
import os

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage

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


async def main():

    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()

    named_tools = {tool.name: tool for tool in tools}

    print("\nAvailable tools:")
    for tool_name in named_tools:
        print(f"  - {tool_name}")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    llm_with_tools = llm.bind_tools(tools)

    prompt = "Summarize all my expenses by category using the expense tracker tool."

    messages = [HumanMessage(content=prompt)]

    max_iterations = 10

    for step in range(max_iterations):

        print(f"\n{'=' * 80}")
        print(f"AGENT STEP {step + 1}")
        print(f"{'=' * 80}")

        response = await llm_with_tools.ainvoke(messages)

        print("\nLLM Response:")
        print(response)

        messages.append(response)

        if not getattr(response, "tool_calls", None):

            print("\nFinal Answer:")
            print(response.content)
            return

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call["id"]

            print(f"\nCalling Tool: {tool_name}")
            print(f"Arguments: {tool_args}")

            try:

                result = await named_tools[tool_name].ainvoke(tool_args)

                print(f"\nTool Result:")
                print(result)

                tool_message = ToolMessage(
                    tool_call_id=tool_call_id,
                    content=json.dumps(result, default=str)
                )

                messages.append(tool_message)

            except Exception as e:

                print(f"\nTool Error: {e}")

                error_message = ToolMessage(
                    tool_call_id=tool_call_id,
                    content=f"Tool execution failed: {str(e)}"
                )

                messages.append(error_message)

    print("\nReached maximum iterations without final answer.")


if __name__ == "__main__":
    asyncio.run(main())