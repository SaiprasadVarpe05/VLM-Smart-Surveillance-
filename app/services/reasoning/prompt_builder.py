from typing import Dict, List, Optional, Any
import json
import logging

logger = logging.getLogger(__name__)

class PromptBuilder:
    """Builds surveillance-focused prompts for Qwen2.5-VL reasoning."""

    def build_prompt(self, context: Dict[str, Any], frame_description: str = "") -> str:
        """
        Builds a comprehensive surveillance prompt using the provided context.
        
        Args:
            context: Structured context dictionary from ContextBuilder.
            frame_description: Optional pre-generated description of the frame.
            
        Returns:
            A formatted prompt string for the model.
        """
        prompt_parts = [
            "You are a surveillance analyst reviewing a security camera frame.",
            "",
            f"Detected objects: {json.dumps(context.get('object_summary', {}))}",
            f"Loitering (over 30s): {', '.join(map(str, context.get('loitering_suspects', [])))}",
            f"Recent events: {'; '.join(context.get('recent_event_log', []))}",
            "",
            "Describe what is HAPPENING in the scene. Include movements, ",
            "interactions, suspicious behaviour, and anomalies.",
            "",
            "Reply ONLY in this JSON format, no markdown:",
            "{",
            '  "scene_description": "what is happening in natural language",',
            '  "detected_objects": [{"type": "string", "count": 0}],',
            '  "activities": [{"type": "string", "risk_level": "low|medium|high|critical"}],',
            '  "risk_level": "low|medium|high|critical",',
            '  "risk_factors": ["string"],',
            '  "recommendations": ["string"],',
            '  "confidence": 0.0',
            "}"
        ]
        
        return "\n".join(prompt_parts)

class SurveillancePromptBuilder:
    """Builds surveillance-focused prompts for Qwen2.5-VL reasoning."""
    
    def __init__(self):
        self.base_prompt_template = self._load_base_template()
    
    def build_surveillance_prompt(
        self,
        context: Dict[str, Any],
        historical_context: Optional[List[Dict]] = None,
        temporal_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Build surveillance-focused prompt with context and temporal memory."""
        
        try:
            # Build contextual information
            context_info = self._build_context_info(context)
            historical_info = self._build_historical_info(historical_context) if historical_context else ""
            temporal_info = self._build_temporal_info(temporal_context) if temporal_context else ""
            
            # Construct the full prompt with temporal context
            prompt = self.base_prompt_template.format(
                context_info=context_info,
                historical_info=historical_info,
                temporal_info=temporal_info
            )
            
            logger.info("Surveillance prompt built successfully with temporal context")
            return prompt
            
        except Exception as e:
            logger.error(f"Error building surveillance prompt: {e}")
            return self._fallback_prompt()
    
    def _load_base_template(self) -> str:
        """Load the base surveillance prompt template."""
        return """You are an expert surveillance intelligence analyst. Analyze the provided image and context to identify suspicious activities, abnormal behaviors, and potential safety risks.

CURRENT FRAME CONTEXT:
{context_info}

{historical_info}

TEMPORAL SURVEILLANCE HISTORY:
{temporal_info}

ANALYSIS FOCUS:
1. **Suspicious Activity Detection**: Identify any unusual or suspicious behaviors that may indicate potential threats
2. **Abnormal Behavior Recognition**: Detect behaviors that deviate from normal patterns
3. **Safety Risk Assessment**: Evaluate potential safety hazards and security risks
4. **Temporal Reasoning**: Use historical surveillance data to understand patterns and continuity
5. **Contextual Analysis**: Consider how current events relate to previous surveillance observations

TEMPORAL ANALYSIS INSTRUCTIONS:
- Compare current frame with recent surveillance history
- Identify behavior patterns, object persistence, and activity continuity
- Detect loitering, repeated suspicious behaviors, or abnormal movement sequences
- Consider object abandonment, new appearances, or rapid risk escalation
- Use temporal context to improve accuracy of threat assessment

RESPONSE REQUIREMENTS:
- Respond ONLY with valid JSON format
- Focus exclusively on surveillance-relevant information
- Provide specific, actionable insights
- Include confidence levels for all assessments
- Leverage temporal history for more accurate analysis

RESPONSE FORMAT:
{{
    "scene_description": "Brief description of the surveillance scene",
    "suspicious_activities": [
        {{
            "activity": "specific suspicious activity",
            "risk_level": "low|medium|high|critical",
            "confidence": 0.0,
            "description": "detailed description of the suspicious activity"
        }}
    ],
    "abnormal_behaviors": [
        {{
            "behavior": "specific abnormal behavior",
            "severity": "low|medium|high|critical",
            "confidence": 0.0,
            "description": "description of why this behavior is abnormal"
        }}
    ],
    "safety_risks": [
        {{
            "risk": "specific safety risk",
            "urgency": "low|medium|high|critical",
            "confidence": 0.0,
            "description": "description of the safety risk"
        }}
    ],
    "contextual_insights": [
        {{
            "insight": "contextual observation",
            "relevance": "low|medium|high|critical",
            "description": "why this insight matters for surveillance"
        }}
    ],
    "overall_risk_assessment": {{
        "risk_level": "low|medium|high|critical",
        "confidence": 0.0,
        "primary_concerns": ["concern1", "concern2"],
        "recommended_actions": ["action1", "action2"]
    }}
}}

CRITICAL: Your response must be valid JSON only. Do not include any explanatory text outside the JSON structure."""
    
    def _build_context_info(self, context: Dict[str, Any]) -> str:
        """Build formatted context information."""
        if not context:
            return "No context available"
        
        info_parts = []
        
        # Camera and timestamp
        camera = context.get('camera', 'Unknown')
        timestamp = context.get('timestamp', 'Unknown')
        info_parts.append(f"Camera: {camera}")
        info_parts.append(f"Time: {timestamp}")
        
        # Objects detected
        objects = context.get('objects_detected', [])
        if objects:
            info_parts.append(f"Objects detected: {', '.join(objects)}")
        else:
            info_parts.append("Objects detected: None")
        
        # Tracking summary
        tracking = context.get('tracking_summary', [])
        if tracking:
            info_parts.append(f"Tracking info: {', '.join(tracking)}")
        
        # Motion level
        motion = context.get('motion_level', 'unknown')
        info_parts.append(f"Motion level: {motion}")
        
        # Frame metadata
        metadata = context.get('frame_metadata', {})
        if metadata:
            for key, value in metadata.items():
                info_parts.append(f"{key}: {value}")
        
        return '\n'.join(info_parts)
    
    def _build_historical_info(self, historical_context: List[Dict]) -> str:
        """Build historical context information."""
        if not historical_context:
            return ""
        
        info_parts = ["HISTORICAL CONTEXT:"]
        
        # Summarize recent activity
        recent_objects = set()
        recent_activities = []
        motion_trend = []
        
        for ctx in historical_context[-5:]:  # Last 5 contexts
            objects = ctx.get('objects_detected', [])
            recent_objects.update(objects)
            
            tracking = ctx.get('tracking_summary', [])
            recent_activities.extend(tracking)
            
            motion = ctx.get('motion_level', 'unknown')
            motion_trend.append(motion)
        
        if recent_objects:
            info_parts.append(f"Recent objects: {', '.join(list(recent_objects)[:10])}")
        
        if recent_activities:
            info_parts.append(f"Recent activities: {', '.join(recent_activities[:5])}")
        
        if motion_trend:
            info_parts.append(f"Motion trend: {' -> '.join(motion_trend[-3:])}")
        
        return '\n'.join(info_parts)
    
    def _build_temporal_info(self, temporal_context: Dict[str, Any]) -> str:
        """Build temporal context information from surveillance history."""
        if not temporal_context or not temporal_context.get('has_history', False):
            return "No temporal surveillance history available"
        
        info_parts = ["TEMPORAL SURVEILLANCE CONTEXT:"]
        
        # Add context summary
        context_summary = temporal_context.get('context_summary', '')
        if context_summary:
            info_parts.append(f"Summary: {context_summary}")
        
        # Add reasoning points
        reasoning_points = temporal_context.get('reasoning_points', [])
        if reasoning_points:
            info_parts.append("Key temporal observations:")
            for point in reasoning_points[:5]:  # Limit to top 5 points
                info_parts.append(f"  - {point}")
        
        # Add risk trend
        risk_trend = temporal_context.get('risk_trend', {})
        if risk_trend.get('trend') and risk_trend['trend'] != 'stable':
            info_parts.append(f"Risk trend: {risk_trend['trend']} (current: {risk_trend.get('current_risk', 'unknown')})")
        
        # Add activity continuity
        activity_continuity = temporal_context.get('activity_continuity', {})
        if activity_continuity.get('continuity') == 'active':
            persistent_objects = activity_continuity.get('persistent_objects', [])
            if persistent_objects:
                obj_names = [obj['object'] for obj in persistent_objects[:3]]
                info_parts.append(f"Persistent objects: {', '.join(obj_names)}")
        
        # Add temporal patterns
        temporal_patterns = temporal_context.get('temporal_patterns', {})
        
        # Repeated behaviors
        repeated_behaviors = temporal_patterns.get('repeated_behaviors', [])
        if repeated_behaviors:
            behaviors = [f"{b['behavior']} ({b['count']}x)" for b in repeated_behaviors[:3]]
            info_parts.append(f"Repeated behaviors: {', '.join(behaviors)}")
        
        # Prolonged activities
        prolonged_activities = temporal_patterns.get('prolonged_activities', [])
        if prolonged_activities:
            prolonged = [f"{p['object']} ({p['duration']:.0f}s)" for p in prolonged_activities[:3]]
            info_parts.append(f"Prolonged presence: {', '.join(prolonged)}")
        
        # Add time span
        time_span = temporal_context.get('time_span', {})
        if time_span.get('duration_seconds', 0) > 0:
            duration = time_span['duration_seconds']
            info_parts.append(f"Analysis window: {duration:.0f} seconds")
        
        return '\n'.join(info_parts)
    
    def _fallback_prompt(self) -> str:
        """Fallback prompt when building fails."""
        return """You are a surveillance analyst. Analyze the image for suspicious activities and respond with valid JSON only.

{
    "scene_description": "Scene analysis unavailable",
    "suspicious_activities": [],
    "abnormal_behaviors": [],
    "safety_risks": [],
    "contextual_insights": [],
    "overall_risk_assessment": {
        "risk_level": "low",
        "confidence": 0.0,
        "primary_concerns": ["Prompt building failed"],
        "recommended_actions": ["Check system status"]
    }
}"""
    
    def validate_prompt_response(self, response: str) -> bool:
        """Validate that the response is properly formatted JSON."""
        try:
            # Try to parse JSON
            data = json.loads(response)
            
            # Check required fields
            required_fields = [
                'scene_description',
                'suspicious_activities', 
                'abnormal_behaviors',
                'safety_risks',
                'contextual_insights',
                'overall_risk_assessment'
            ]
            
            for field in required_fields:
                if field not in data:
                    logger.warning(f"Missing required field in response: {field}")
                    return False
            
            return True
            
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON response: {e}")
            return False
        except Exception as e:
            logger.error(f"Error validating response: {e}")
            return False
