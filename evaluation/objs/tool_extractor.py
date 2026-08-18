#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tool extractor for Qwen model responses.
"""

import json
import re
from json import JSONDecoder
from typing import List
from loguru import logger
from .data_models import ToolCall


def _normalize_trailing_commas(s: str) -> str:
    """Remove trailing commas before ``}`` or ``]`` (common in model-generated JSON)."""
    return re.sub(r",(\s*[}\]])", r"\1", s)


def _find_matching_bracket_end(s: str, start: int) -> int:
    """Index after the ``]`` that closes the ``[`` at ``start``. Ignores brackets inside JSON strings."""
    if start >= len(s) or s[start] != "[":
        return -1
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
            continue
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _find_matching_brace_end(s: str, start: int) -> int:
    """Index after the ``}`` that closes the ``{`` at ``start``. Ignores braces inside JSON strings."""
    if start >= len(s) or s[start] != "{":
        return -1
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _parse_tool_call_json(json_str: str):
    """
    Parse a single JSON object or array from ``json_str``, tolerating trailing commas,
    ``Extra data`` after valid JSON, and ``]`` / ``}`` inside string values (naive
    bracket counting used to truncate too early).
    """
    json_str = json_str.strip()
    if not json_str:
        return None
    decoder = JSONDecoder()
    normalized = _normalize_trailing_commas(json_str)
    unique_candidates: list[str] = []
    for c in (json_str, normalized):
        if c not in unique_candidates:
            unique_candidates.append(c)
    for candidate in unique_candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as e:
            if "Extra data" in str(e):
                try:
                    return decoder.raw_decode(candidate)[0]
                except json.JSONDecodeError:
                    continue
    # Slice to one top-level value with string-aware bracket/brace matching, then parse
    for candidate in (json_str, normalized):
        if candidate.startswith("{"):
            end = _find_matching_brace_end(candidate, 0)
            if end > 0:
                for frag in (candidate[:end], _normalize_trailing_commas(candidate[:end])):
                    try:
                        return json.loads(frag)
                    except json.JSONDecodeError:
                        continue
        elif candidate.startswith("["):
            end = _find_matching_bracket_end(candidate, 0)
            if end > 0:
                for frag in (candidate[:end], _normalize_trailing_commas(candidate[:end])):
                    try:
                        return json.loads(frag)
                    except json.JSONDecodeError:
                        continue
    return None


class QwenToolExtractor:
    """Extract tool calls from Qwen model responses."""
    
    @staticmethod
    def extract_tool_calls(content: str) -> List[ToolCall]:
        """
        Extract tool calls from response content.
        Handles three formats:
        1. JSON object (single tool call) wrapped in <tool_call></tool_call>: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
        2. JSON array (multiple tool calls) wrapped in <tool_call></tool_call>: <tool_call>[{"name": "...", "arguments": {...}}, ...]</tool_call>
        3. Plain text (no tags, no tool calls): just regular text
        
        Args:
            content: Response content string
            
        Returns:
            List of ToolCall objects, or empty list if no tool calls found or on error
        """
        try:
            tool_calls = []
            
            # Ensure content is a string
            if not isinstance(content, str):
                content = str(content)
            
            content = content.strip()
            if not content:
                return []
            
            # Check if content contains <tool_call></tool_call> tags
            if '<tool_call>' not in content or '</tool_call>' not in content:
                # No tags found - this is plain text, return empty list
                return []
            
            # Extract from <tool_call></tool_call> tags
            start_idx = 0
            
            while True:
                # Find the next <tool_call> tag
                open_tag_start = content.find('<tool_call>', start_idx)
                if open_tag_start == -1:
                    break
                
                # Find the corresponding </tool_call> tag
                open_tag_end = open_tag_start + len('<tool_call>')
                close_tag_start = content.find('</tool_call>', open_tag_end)
                
                if close_tag_start == -1:
                    # No closing tag found, skip this one
                    start_idx = open_tag_end
                    continue
                
                # Extract the content between tags
                json_str = content[open_tag_end:close_tag_start].strip()
                
                # Skip empty tags
                if not json_str:
                    start_idx = close_tag_start + len('</tool_call>')
                    continue
                
                parsed = _parse_tool_call_json(json_str)
                if parsed is None:
                    logger.debug(
                        "Could not parse JSON inside <tool_call> (first 240 chars): {!r}",
                        json_str[:240],
                    )
                    start_idx = close_tag_start + len('</tool_call>')
                    continue

                # Now process the parsed JSON
                try:
                    # Case 1: Single tool call (dict with "name" and "arguments")
                    if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                        name = parsed.get("name", "")
                        arguments = parsed.get("arguments", {})
                        
                        # Handle string arguments
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                # Try to fix common issues (single quotes, etc.)
                                try:
                                    arguments = json.loads(arguments.replace("'", '"'))
                                except json.JSONDecodeError:
                                    # Skip this tool call if arguments can't be parsed
                                    start_idx = close_tag_start + len('</tool_call>')
                                    continue
                        
                        tool_calls.append(ToolCall(name=name, arguments=arguments))
                    
                    # Case 2: List of tool calls (array)
                    elif isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and "name" in item and "arguments" in item:
                                name = item.get("name", "")
                                arguments = item.get("arguments", {})
                                
                                # Handle string arguments
                                if isinstance(arguments, str):
                                    try:
                                        arguments = json.loads(arguments)
                                    except json.JSONDecodeError:
                                        # Try to fix common issues (single quotes, etc.)
                                        try:
                                            arguments = json.loads(arguments.replace("'", '"'))
                                        except json.JSONDecodeError:
                                            # Skip this item if arguments can't be parsed
                                            continue
                                
                                tool_calls.append(ToolCall(name=name, arguments=arguments))
                    else:
                        # Not a valid tool call format, skip
                        pass
                
                except (KeyError, TypeError) as e:
                    # Skip this tool call on processing error
                    logger.warning(f"Failed to process tool call: {e}")
                
                # Move to next potential tool call
                start_idx = close_tag_start + len('</tool_call>')
            
            # Return tool calls (empty list if none found)
            return tool_calls
        
        except Exception as e:
            # Catch any unexpected errors and return empty list
            logger.warning(f"Error in extract_tool_calls: {e}")
            return []
   
    @staticmethod
    def extract_final_answer(content: str) -> str:
        """Extract final answer, removing tool calls and reasoning tags."""
        # Remove <tool_call></tool_call> blocks
        remaining = re.sub(r'<tool_call>.*?</tool_call>', '', content, flags=re.DOTALL)
        
        # Remove <think> tags if present
        remaining = re.sub(r'<think>.*?</think>', '', remaining, flags=re.DOTALL)
        remaining = re.sub(r'<\|im_start\|>.*?<\|im_end\|>', '', remaining, flags=re.DOTALL)
        
        return remaining.strip()
