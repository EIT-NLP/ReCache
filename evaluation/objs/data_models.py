#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data models for evaluation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class ToolCall:
    """Represents a tool call with name and arguments."""
    name: str
    arguments: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "name": self.name,
            "arguments": self.arguments
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        """Create from dictionary."""
        return cls(
            name=data.get("name", ""),
            arguments=data.get("arguments", {})
        )


@dataclass
class TurnResult:
    """Stores results for a single turn in multi-turn conversation."""
    turn_id: int
    ground_truth_tool_calls: List[ToolCall]
    predicted_tool_calls: List[ToolCall]
    ground_truth_response: Optional[str] = None
    predicted_response: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    performance_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Stores evaluation results for a single sample."""
    sample_id: int
    ground_truth_answer: str
    predicted_answer: str
    ground_truth_tool_calls: List[ToolCall]
    predicted_tool_calls: List[ToolCall]
    turn_results: List[TurnResult] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    tool_list: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None

