import sys

import bm25s

try:
    from mcp.server import MCPServer  # mcp 2 and later
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # mcp 1

def create_mcp_server(index_dir: str, port: int = 8000):
    """
    Create an MCP server for a saved BM25S index. Works with mcp 1 and mcp 2.

    Startup messages go to stderr, because stdout carries the MCP protocol.

    Args:
        index_dir: Path to a saved BM25S index, including its corpus.
        port: Not used. The server talks over stdio.
    """
    # Initialize the MCP server
    mcp = MCPServer("bm25s")

    # Load the index
    # stdout carries the MCP protocol, so messages for people go to stderr
    print(f"Loading index from {index_dir}...", file=sys.stderr)
    retriever = bm25s.BM25.load(index_dir, load_corpus=True)
    print("Index loaded successfully.", file=sys.stderr)

    @mcp.tool()
    def retrieve(query: str, k: int = 10) -> str:
        """
        Retrieve documents from the index based on the query.
        
        Args:
            query: The search query string.
            k: The number of documents to retrieve.
        """
        # Tokenize the query
        query_tokens = bm25s.tokenize(query)
        
        # Retrieve documents
        results = retriever.retrieve(query_tokens, k=k)
        
        # Format results
        output = []
        for i, (doc, score) in enumerate(zip(results.documents[0], results.scores[0])):
            output.append(f"Rank {i+1} (Score: {score:.4f}):\n{doc}\n")
            
        return "\n".join(output)

    @mcp.tool()
    def get_info() -> str:
        """
        Get information about the loaded index.
        """
        return f"BM25S Index Info:\n- Vocab Size: {len(retriever.vocab_dict)}\n- Num Docs: {retriever.scores['num_docs']}\n- Backend: {retriever.backend}"

    return mcp

def main(index_dir: str, port: int = 8000):
    mcp = create_mcp_server(index_dir, port)
    mcp.run()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run BM25S MCP Server")
    parser.add_argument("--index-dir", required=True, help="Path to the BM25S index directory")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    args = parser.parse_args()
    
    main(args.index_dir, args.port)
