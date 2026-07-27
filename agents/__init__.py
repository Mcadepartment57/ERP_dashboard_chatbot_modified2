"""
LangGraph multi-agent system for the ERP NL2SQL chatbot.

Architecture:
  Supervisor → Router → [Schema/Entity → SQL Author → Critic] | [Knowledge] → Presenter

Entry point: agents.graph.build_graph(deps)
"""
