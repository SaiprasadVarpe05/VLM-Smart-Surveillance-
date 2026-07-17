from typing import Dict, List, Any, Optional, Tuple
import logging
from .reasoning_models import (
    RiskAssessment, RiskLevel, SuspiciousIndicator, 
    ActivitySummary, DetectedObject, SceneAnalysis
)

logger = logging.getLogger(__name__)

class RiskEngine:
    """Contextual risk scoring engine for surveillance intelligence."""
    
    def __init__(self):
        # Risk weights for different factors
        self.motion_weights = {
            "low": 0.1,
            "medium": 0.3,
            "high": 0.6,
            "critical": 0.9
        }
        
        # Object risk weights
        self.object_risk_weights = {
            "person": 0.3,
            "vehicle": 0.4,
            "weapon": 0.9,
            "backpack": 0.2,
            "bag": 0.2,
            "knife": 0.9,
            "gun": 1.0,
            "fire": 0.8,
            "smoke": 0.7
        }
        
        # Suspicious indicator weights
        self.indicator_weights = {
            "loitering": 0.4,
            "unauthorized_access": 0.8,
            "unusual_behavior": 0.6,
            "suspicious_movement": 0.7,
            "restricted_area": 0.9,
            "after_hours_activity": 0.7,
            "crowd_formation": 0.5,
            "vehicle_loitering": 0.6,
            "object_abandonment": 0.8
        }
        
        # Risk level thresholds
        self.risk_thresholds = {
            RiskLevel.LOW: 0.0,
            RiskLevel.MEDIUM: 0.3,
            RiskLevel.HIGH: 0.6,
            RiskLevel.CRITICAL: 0.8
        }
    
    def calculate_contextual_risk(
        self,
        motion_level: str,
        suspicious_indicators: List[SuspiciousIndicator],
        objects_detected: List[DetectedObject],
        tracking_summary: Optional[Dict] = None,
        activities: Optional[List[ActivitySummary]] = None,
        scene_context: Optional[Dict] = None
    ) -> RiskAssessment:
        """Calculate contextual risk score based on multiple factors."""
        
        try:
            contributing_factors = {}
            reasoning = []
            
            # 1. Motion level contribution
            motion_score = self.motion_weights.get(motion_level.lower(), 0.1)
            contributing_factors["motion_level"] = motion_score
            reasoning.append(f"Motion level '{motion_level}' contributes {motion_score:.2f} to risk")
            
            # 2. Suspicious indicators contribution
            indicator_score = self._calculate_indicator_risk(suspicious_indicators)
            contributing_factors["suspicious_indicators"] = indicator_score
            if suspicious_indicators:
                reasoning.append(f"{len(suspicious_indicators)} suspicious indicators contribute {indicator_score:.2f} to risk")
            
            # 3. Object risk contribution
            object_score = self._calculate_object_risk(objects_detected)
            contributing_factors["objects_detected"] = object_score
            if objects_detected:
                reasoning.append(f"Detected objects contribute {object_score:.2f} to risk")
            
            # 4. Tracking duration contribution
            tracking_score = self._calculate_tracking_risk(tracking_summary)
            contributing_factors["tracking_duration"] = tracking_score
            if tracking_summary and tracking_score > 0:
                reasoning.append(f"Tracking patterns contribute {tracking_score:.2f} to risk")
            
            # 5. Activity risk contribution
            activity_score = self._calculate_activity_risk(activities)
            contributing_factors["activities"] = activity_score
            if activities:
                reasoning.append(f"Activity patterns contribute {activity_score:.2f} to risk")
            
            # 6. Scene context contribution
            context_score = self._calculate_context_risk(scene_context)
            contributing_factors["scene_context"] = context_score
            if context_score > 0:
                reasoning.append(f"Scene context contributes {context_score:.2f} to risk")
            
            # Calculate weighted final score
            total_score = self._calculate_weighted_score(contributing_factors)
            
            # Determine risk level
            risk_level = self._determine_risk_level(total_score)
            
            # Generate recommended action
            recommended_action = self._generate_recommended_action(risk_level, contributing_factors)
            
            # Calculate confidence based on data quality
            confidence = self._calculate_confidence(contributing_factors)
            
            assessment = RiskAssessment(
                numeric_score=total_score,
                risk_level=risk_level,
                reasoning=reasoning,
                confidence=confidence,
                recommended_action=recommended_action,
                contributing_factors=contributing_factors
            )
            
            logger.info(f"Risk assessment completed: {risk_level.value} ({total_score:.3f})")
            return assessment
            
        except Exception as e:
            logger.error(f"Error calculating contextual risk: {e}")
            return self._fallback_risk_assessment()
    
    def _calculate_indicator_risk(self, indicators: List[SuspiciousIndicator]) -> float:
        """Calculate risk from suspicious indicators."""
        if not indicators:
            return 0.0
        
        total_risk = 0.0
        for indicator in indicators:
            base_weight = self.indicator_weights.get(indicator.indicator_type, 0.5)
            severity_multiplier = {
                RiskLevel.LOW: 0.5,
                RiskLevel.MEDIUM: 0.7,
                RiskLevel.HIGH: 0.9,
                RiskLevel.CRITICAL: 1.0
            }.get(indicator.severity, 0.5)
            
            indicator_risk = base_weight * severity_multiplier * indicator.confidence
            total_risk = max(total_risk, indicator_risk)  # Use max for multiple indicators
        
        return min(total_risk, 1.0)
    
    def _calculate_object_risk(self, objects: List[DetectedObject]) -> float:
        """Calculate risk from detected objects."""
        if not objects:
            return 0.0
        
        total_risk = 0.0
        for obj in objects:
            object_weight = self.object_risk_weights.get(obj.object_class.lower(), 0.2)
            count_multiplier = min(obj.count / 3.0, 1.0)  # Scale by count, max at 3
            object_risk = object_weight * count_multiplier * obj.confidence
            total_risk = max(total_risk, object_risk)  # Use max for multiple objects
        
        return min(total_risk, 1.0)
    
    def _calculate_tracking_risk(self, tracking_summary: Optional[Dict]) -> float:
        """Calculate risk from tracking patterns."""
        if not tracking_summary:
            return 0.0
        
        risk_score = 0.0
        
        # Long tracking duration increases risk
        avg_duration = tracking_summary.get("avg_track_duration", {})
        for obj_type, duration in avg_duration.items():
            if duration > 30:  # More than 30 seconds
                risk_score += 0.3
            elif duration > 10:  # More than 10 seconds
                risk_score += 0.1
        
        # High number of active tracks
        active_tracks = tracking_summary.get("active_tracks", 0)
        if active_tracks > 5:
            risk_score += 0.2
        elif active_tracks > 2:
            risk_score += 0.1
        
        return min(risk_score, 1.0)
    
    def _calculate_activity_risk(self, activities: Optional[List[ActivitySummary]]) -> float:
        """Calculate risk from activity patterns."""
        if not activities:
            return 0.0
        
        risk_score = 0.0
        for activity in activities:
            if activity.activity_type.value in ["suspicious", "threatening"]:
                risk_score += 0.4 * activity.confidence
            elif activity.activity_type.value == "abnormal":
                risk_score += 0.2 * activity.confidence
        
        return min(risk_score, 1.0)
    
    def _calculate_context_risk(self, scene_context: Optional[Dict]) -> float:
        """Calculate risk from scene context."""
        if not scene_context:
            return 0.0
        
        risk_score = 0.0
        
        # Time-based risk
        timestamp = scene_context.get("timestamp", 0)
        hour = int(timestamp // 3600) % 24
        if hour < 6 or hour > 22:  # Night hours
            risk_score += 0.2
        
        # Location-based risk
        location = scene_context.get("location", "").lower()
        if "restricted" in location or "private" in location:
            risk_score += 0.5
        
        return min(risk_score, 1.0)
    
    def _calculate_weighted_score(self, factors: Dict[str, float]) -> float:
        """Calculate weighted final risk score."""
        weights = {
            "motion_level": 0.15,
            "suspicious_indicators": 0.35,
            "objects_detected": 0.20,
            "tracking_duration": 0.10,
            "activities": 0.15,
            "scene_context": 0.05
        }
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for factor, score in factors.items():
            weight = weights.get(factor, 0.1)
            weighted_sum += score * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _determine_risk_level(self, score: float) -> RiskLevel:
        """Determine risk level from numeric score."""
        if score >= self.risk_thresholds[RiskLevel.CRITICAL]:
            return RiskLevel.CRITICAL
        elif score >= self.risk_thresholds[RiskLevel.HIGH]:
            return RiskLevel.HIGH
        elif score >= self.risk_thresholds[RiskLevel.MEDIUM]:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def _generate_recommended_action(self, risk_level: RiskLevel, factors: Dict[str, float]) -> str:
        """Generate recommended action based on risk level and contributing factors."""
        actions = {
            RiskLevel.LOW: "Continue normal monitoring",
            RiskLevel.MEDIUM: "Increase attention and monitor closely",
            RiskLevel.HIGH: "Alert security personnel and prepare response",
            RiskLevel.CRITICAL: "Immediate security response required"
        }
        
        base_action = actions.get(risk_level, "Continue monitoring")
        
        # Add specific recommendations based on high contributing factors
        if factors.get("suspicious_indicators", 0) > 0.5:
            base_action += " - Investigate suspicious indicators"
        if factors.get("objects_detected", 0) > 0.6:
            base_action += " - Verify detected objects"
        if factors.get("tracking_duration", 0) > 0.3:
            base_action += " - Review tracking patterns"
        
        return base_action
    
    def _calculate_confidence(self, factors: Dict[str, float]) -> float:
        """Calculate confidence in risk assessment based on data quality."""
        # Higher confidence with more data sources
        data_sources = len([f for f, s in factors.items() if s > 0])
        
        # Base confidence on number of active factors
        base_confidence = min(data_sources / 4.0, 0.9)
        
        # Adjust based on factor consistency
        max_factor = max(factors.values()) if factors else 0
        min_factor = min([s for s in factors.values() if s > 0], default=0)
        
        if max_factor > 0 and min_factor > 0:
            consistency = 1.0 - (max_factor - min_factor)
            base_confidence *= consistency
        
        return max(base_confidence, 0.3)  # Minimum confidence of 0.3
    
    def _fallback_risk_assessment(self) -> RiskAssessment:
        """Fallback risk assessment when calculation fails."""
        return RiskAssessment(
            numeric_score=0.1,
            risk_level=RiskLevel.LOW,
            reasoning=["Risk calculation failed - using conservative estimate"],
            confidence=0.3,
            recommended_action="Check system status and retry analysis",
            contributing_factors={"error": 0.1}
        )

# TODO: Add semantic memory integration for historical risk patterns
# TODO: Add temporal reasoning for time-based risk assessment
# TODO: Add vector database integration for similarity-based risk scoring
# TODO: Add camera agent reasoning for multi-camera risk coordination
# TODO: Add machine learning models for adaptive risk scoring
