#!/usr/bin/env python3
"""简单的MCP服务器测试脚本"""
import asyncio
import json
import os
import sys

async def test_mcp_server():
    """测试MCP服务器"""
    env = os.environ.copy()
    env.update({
        'QDRANT_USE_MEMORY': 'true',
        'EMBEDDING_PROVIDER': 'mock',
        'MARKDOWN_FOLDERS': '/tmp'
    })
    
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        '-m', 'wandering_rag.cli', 'mcp', 'run-server', '--transport', 'stdio',
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env
    )
    
    print("✅ 服务器启动成功")
    
    # Step 1: Initialize
    print("📤 发送 initialize 请求...")
    init_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"}
        }
    }
    proc.stdin.write(json.dumps(init_request).encode() + b'\n')
    await proc.stdin.drain()
    
    # Read response
    response_line = await asyncio.wait_for(proc.stdout.readline(), 10)
    response = json.loads(response_line.decode())
    print(f"📥 收到响应: {response.get('result', {}).get('serverInfo', {}).get('name', 'unknown')}")
    
    # Step 2: Send initialized notification
    print("📤 发送 initialized 通知...")
    initialized_request = {
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }
    proc.stdin.write(json.dumps(initialized_request).encode() + b'\n')
    await proc.stdin.drain()
    
    # Step 3: List tools
    print("📤 发送 tools/list 请求...")
    tools_request = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }
    proc.stdin.write(json.dumps(tools_request).encode() + b'\n')
    await proc.stdin.drain()
    
    # Read response
    response_line = await asyncio.wait_for(proc.stdout.readline(), 10)
    response = json.loads(response_line.decode())
    
    if "result" in response and "tools" in response["result"]:
        tools = response["result"]["tools"]
        print(f"✅ 成功获取到 {len(tools)} 个工具:")
        for i, tool in enumerate(tools, 1):
            print(f"   {i}. {tool.get('name', 'unknown')}")
    else:
        print("❌ 未能获取工具列表")
        print(f"响应: {response}")
    
    proc.terminate()
    await proc.wait()
    print("\n✅ 测试完成")

if __name__ == "__main__":
    asyncio.run(test_mcp_server())