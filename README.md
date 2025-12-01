
# Learner Persona Recommendation System

This project provides AI-powered learning recommendations for different employee personas based on their learning behaviors, preferences, and performance patterns.

## 📊 Project Overview

The system analyzes employee learning data to identify 5 distinct learner personas and generates personalized module recommendations for each persona type.

## 🎯 Learner Personas

1. **Strategic Achiever**: High efficiency, selective engagement  
2. **Engaged Explorer**: Curious, high activity, experimental  
3. **Selective Specialist**: Depth over breadth, expert focus  
4. **Compliance Completer**: Task-oriented, requirement-driven  
5. **Struggling Newcomer**: Needs foundational support  

## 📁 Files Included

- `learning_persona_recommendations.py`  
- `sample_persona_recommendations.md`  
- `persona_recommendation_report.md`  
- `persona_recommendation_comparison.png`  
- `learning_data_with_persona_scores.csv`  
- `requirements.txt`  

## 🚀 Quick Start

```python
from learning_persona_recommendations import PersonaRecommendationGenerator

# Initialize generator
generator = PersonaRecommendationGenerator("cleaned_employee_learning_data.csv")

# Run complete pipeline
generator.run_complete_pipeline()
```

## 🔧 Sample Output

The system generates top 5 module recommendations for each persona with:
- Personalized scoring based on persona characteristics  
- Module quality metrics (ratings, completion rates)  
- Format and duration optimization  
- Department relevance alignment  

## 🔧 Technical Details

- **Scoring Method:** Weighted hybrid scoring with persona-specific adjustments  
- **Data Processing:** Pandas for data manipulation and analysis  
- **Visualization:** Matplotlib / Seaborn for comparative charts  
- **Normalization:** Min-max scaling for consistent scoring  

## 📋 Requirements

See `requirements.txt` for full dependency list.

---

Generated on: 2025-12-01 15:47:00
