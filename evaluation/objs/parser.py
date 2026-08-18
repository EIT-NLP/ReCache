#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parser for ShareGPT format datasets.
"""

import json
from typing import Dict, List, Any, Optional
from loguru import logger
from .data_models import ToolCall


class ShareGPTParser:
    """Parser for ShareGPT format datasets."""
    
    @staticmethod
    def load_dataset(file_path: str) -> List[Dict[str, Any]]:
        """Load ShareGPT format dataset."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def extract_conversation_context(conversation: List[Dict[str, str]], 
                                     up_to_index: int) -> List[Dict[str, str]]:
        """Extract conversation context up to a certain index."""
        return conversation[:up_to_index]
    
    @staticmethod
    def extract_tool_calls_from_conversation(conversation: List[Dict[str, str]]) -> List[ToolCall]:
        """Extract tool calls from ShareGPT conversation format."""
        tool_calls = []
        for msg in conversation:
            if msg.get("from") == "function_call":
                try:
                    # Parse function call JSON
                    func_calls = json.loads(msg.get("value", "[]"))
                    if not isinstance(func_calls, list):
                        func_calls = [func_calls]
                    
                    for func_call in func_calls:
                        if isinstance(func_call, str):
                            func_call = json.loads(func_call)
                        
                        name = func_call.get("name", "")
                        args_str = func_call.get("arguments", "{}")
                        
                        # Parse arguments
                        if isinstance(args_str, str):
                            try:
                                args = json.loads(args_str)
                            except json.JSONDecodeError:
                                # Try to fix common JSON issues
                                args_str = args_str.replace("'", '"')
                                args = json.loads(args_str)
                        else:
                            args = args_str
                        
                        tool_calls.append(ToolCall(name=name, arguments=args))
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Failed to parse tool call: {e}")
                    continue
        
        return tool_calls
    
    @staticmethod
    def get_final_answer(conversation: List[Dict[str, str]]) -> str:
        """Extract final answer from conversation (last GPT message)."""
        for msg in reversed(conversation):
            if msg.get("from") == "gpt":
                return msg.get("value", "")
        return ""
    
    @staticmethod
    def get_tools_from_sample(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract tools definition from sample."""
        tools_str = sample.get("tools", "[]")
        if isinstance(tools_str, str):
            try:
                return json.loads(tools_str)
            except json.JSONDecodeError:
                return []
        return tools_str if isinstance(tools_str, list) else []
    
    @staticmethod
    def convert_to_user_assistant_only(
        conversation: List[Dict[str, str]],
        embed_observations_in_content: bool = True
    ) -> List[Dict[str, str]]:
        """
        Convert ShareGPT conversation to user/assistant only format for API calls.
        
        This method converts ShareGPT format (human, gpt, function_call, observation)
        to a format that only uses "user" and "assistant" roles. Tool calls and 
        observations are embedded in message content as plain text, since the model
        API will handle formatting internally.
        
        The output format is compatible with OpenAI-style APIs that only accept
        "user" and "assistant" roles. Each message is a dict with "role" and "content"
        keys, ready to be passed to ModelAPIClient.chat().
        
        Args:
            conversation: ShareGPT format conversation list
            embed_tool_calls_in_content: If True, embed tool calls as <tool_call> tags in 
                                        assistant message content. If False, use OpenAI 
                                        tool_calls format (requires "tool" role support).
            embed_observations_in_content: If True, embed observations as <tool_response> 
                                          tags in user message content. If False, use 
                                          "tool" role (requires "tool" role support).
            
        Returns:
            List of messages with only "user" and "assistant" roles, ready for API calls.
            Format: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
            
        Example:
            >>> conversation = [
            ...     {"from": "human", "value": "What is 2+2?"},
            ...     {"from": "function_call", "value": '[{"name": "add", "arguments": "{\\"a\\": 2, \\"b\\": 2}"}]'},
            ...     {"from": "observation", "value": "4"},
            ...     {"from": "gpt", "value": "The answer is 4."}
            ... ]
            >>> messages = ShareGPTParser.convert_to_user_assistant_only(conversation)
            >>> # messages will be:
            >>> # [
            >>> #   {"role": "user", "content": "What is 2+2?"},
            >>> #   {"role": "assistant", "content": "<tool_call>\\n{...}\\n</tool_call>"},
            >>> #   {"role": "user", "content": "<tool_response>\\n4\\n</tool_response>"},
            >>> #   {"role": "assistant", "content": "The answer is 4."}
            >>> # ]
        """
        messages = []
        i = 0
        
        while i < len(conversation):
            msg = conversation[i]
            role = msg.get("from", "")
            content = msg.get("value", "")
            
            if role == "human":
                # User message - convert to "user" role with plain content
                messages.append({"role": "user", "content": content})
                i += 1
                
            elif role == "function_call":
                # Tool call - embed in assistant message content
                try:
                    func_calls = json.loads(content)
                    tool_call_str = json.dumps(func_calls, ensure_ascii=False, indent=2)
                    tool_calls_formatted = f"<tool_call>{tool_call_str}</tool_call>"
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Failed to parse tool call: {e}")
                    tool_calls_formatted = f"<tool_call>{content}</tool_call>"
                # Create assistant message with tool calls in content
                messages.append({"role": "assistant", "content": tool_calls_formatted})
                
                i += 1
                
            elif role == "observation":
                # Tool response - embed in user message content
                if embed_observations_in_content:
                    # Format as user message with tool_response tags
                    formatted_content = f"<tool_response>\n{content}\n</tool_response>"
                    messages.append({"role": "user", "content": formatted_content})
                else:
                    # Use "tool" role (if supported by API)
                    messages.append({"role": "user", "content": content})
                i += 1
                
            elif role == "gpt":
                # Assistant response - plain content
                messages.append({"role": "assistant", "content": content})
                i += 1
                
            else:
                # Unknown role - skip
                logger.warning(f"Unknown role: {role}, skipping message")
                i += 1
        
        return messages

