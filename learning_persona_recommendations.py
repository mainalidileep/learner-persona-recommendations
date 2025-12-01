# learning_persona_recommendations.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class PersonaRecommendationGenerator:
    def __init__(self, data_path):
        """
        Initialize the persona recommendation generator
        """
        self.df = pd.read_csv(data_path)
        self.scored_df = None
        self.persona_recommendations = {}
        
    def calculate_persona_scores(self):
        """
        Calculate enhanced recommendation scores with persona weighting
        """
        print("Step 1: Calculating persona-weighted recommendation scores...")
        
        # Create working copy
        self.scored_df = self.df.copy()
        
        # Calculate base metrics
        module_metrics = self.scored_df.groupby('training_module_id').agg({
            'completion_status': lambda x: (x == 'Completed').mean(),
            'feedback_rating': 'mean',
            'time_spent_minutes': 'mean',
            'employee_id': 'count'
        }).rename(columns={
            'completion_status': 'module_completion_rate',
            'feedback_rating': 'module_avg_rating',
            'time_spent_minutes': 'module_avg_time',
            'employee_id': 'module_attempt_count'
        })
        
        employee_metrics = self.scored_df.groupby('employee_id').agg({
            'completion_status': lambda x: (x == 'Completed').mean(),
            'preferred_learning_style': 'first',
            'department': 'first',
            'role_level': 'first',
            'score': 'mean'
        }).rename(columns={
            'completion_status': 'employee_completion_rate',
            'score': 'employee_avg_score'
        })
        
        # Merge metrics
        self.scored_df = self.scored_df.merge(module_metrics, on='training_module_id', how='left')
        self.scored_df = self.scored_df.merge(employee_metrics, on='employee_id', how='left', suffixes=('', '_employee'))
        
        # Fill missing values
        self.scored_df['module_avg_rating'] = self.scored_df['module_avg_rating'].fillna(3.0)
        self.scored_df['module_completion_rate'] = self.scored_df['module_completion_rate'].fillna(0.5)
        self.scored_df['employee_avg_score'] = self.scored_df['employee_avg_score'].fillna(70.0)
        
        return self.scored_df
    
    def define_persona_profiles(self):
        """
        Define the 5 key learner personas with their characteristics
        """
        print("Step 2: Defining learner personas...")
        
        self.personas = {
            'Strategic Achiever': {
                'description': 'High efficiency, selective engagement, excellent outcomes',
                'characteristics': ['High completion rate', 'Strong quiz performance', 'Time-efficient'],
                'department_focus': ['Compliance', 'IT', 'Corporate Banking'],
                'preferred_formats': ['Quiz', 'Video'],
                'optimal_duration': '45-60 minutes',
                'weight_adjustments': {
                    'learning_style_match': 0.25,
                    'module_quality': 0.25,
                    'time_efficiency': 0.20,
                    'department_relevance': 0.15,
                    'peer_popularity': 0.10,
                    'employee_engagement': 0.05
                }
            },
            'Engaged Explorer': {
                'description': 'High activity, curious, starts many modules but variable completion',
                'characteristics': ['High module attempts', 'Experimental learning', 'Social learner'],
                'department_focus': ['HR', 'Retail Banking', 'Risk'],
                'preferred_formats': ['Video', 'Webinar', 'Article'],
                'optimal_duration': '30-45 minutes',
                'weight_adjustments': {
                    'peer_popularity': 0.25,
                    'learning_style_match': 0.20,
                    'employee_engagement': 0.20,
                    'module_quality': 0.15,
                    'department_relevance': 0.10,
                    'time_efficiency': 0.10
                }
            },
            'Selective Specialist': {
                'description': 'Targeted excellence, depth over breadth, expert in specific areas',
                'characteristics': ['Specialized focus', 'High scores in specialty', 'Selective engagement'],
                'department_focus': ['IT', 'Corporate Banking'],
                'preferred_formats': ['Article', 'Advanced Video'],
                'optimal_duration': '60-90 minutes',
                'weight_adjustments': {
                    'department_relevance': 0.30,
                    'module_quality': 0.25,
                    'learning_style_match': 0.15,
                    'time_efficiency': 0.15,
                    'peer_popularity': 0.10,
                    'employee_engagement': 0.05
                }
            },
            'Compliance Completer': {
                'description': 'Task-oriented, requirement-driven, completes mandatory training',
                'characteristics': ['High compliance completion', 'Mandatory focus', 'Practical orientation'],
                'department_focus': ['Compliance', 'Risk', 'Corporate Banking'],
                'preferred_formats': ['Quiz', 'Video', 'Webinar'],
                'optimal_duration': '30-60 minutes',
                'weight_adjustments': {
                    'department_relevance': 0.35,
                    'module_quality': 0.20,
                    'employee_engagement': 0.15,
                    'learning_style_match': 0.15,
                    'time_efficiency': 0.10,
                    'peer_popularity': 0.05
                }
            },
            'Struggling Newcomer': {
                'description': 'High activity but low completion, needs foundational support',
                'characteristics': ['Variable performance', 'Needs remediation', 'Foundational gaps'],
                'department_focus': ['All departments'],
                'preferred_formats': ['Video', 'Article'],
                'optimal_duration': '20-40 minutes',
                'weight_adjustments': {
                    'employee_engagement': 0.30,
                    'module_quality': 0.25,
                    'time_efficiency': 0.20,
                    'learning_style_match': 0.15,
                    'peer_popularity': 0.05,
                    'department_relevance': 0.05
                }
            }
        }
        
        print("✅ Personas defined:")
        for persona, info in self.personas.items():
            print(f"   - {persona}: {info['description']}")
        
        return self.personas
    
    def calculate_persona_specific_scores(self):
        """
        Calculate recommendation scores specific to each persona
        """
        print("Step 3: Calculating persona-specific recommendation scores...")
        
        # Normalize base features for all personas
        self._normalize_base_features()
        
        # Calculate scores for each persona
        for persona_name, persona_info in self.personas.items():
            weights = persona_info['weight_adjustments']
            
            # Calculate persona-specific score
            self.scored_df[f'recommendation_score_{persona_name.replace(" ", "_").lower()}'] = (
                self.scored_df['learning_style_match'] * weights['learning_style_match'] +
                self.scored_df['department_relevance'] * weights['department_relevance'] +
                self.scored_df['module_quality'] * weights['module_quality'] +
                self.scored_df['time_efficiency'] * weights['time_efficiency'] +
                self.scored_df['employee_engagement'] * weights['employee_engagement'] +
                self.scored_df['peer_popularity'] * weights['peer_popularity']
            ) * 100  # Scale to 0-100
            
            print(f"   ✅ {persona_name} scores calculated")
        
        return self.scored_df
    
    def _normalize_base_features(self):
        """
        Normalize all base features to 0-1 scale
        """
        # Learning Style Match
        def calculate_style_match(row):
            style_format_map = {
                'Kinesthetic': ['Quiz'],
                'Visual': ['Video'],
                'Reading/Writing': ['Article'],
                'Auditory': ['Webinar']
            }
            preferred_formats = style_format_map.get(row['preferred_learning_style'], [])
            return 1.0 if row['module_type'] in preferred_formats else 0.0
        
        self.scored_df['learning_style_match'] = self.scored_df.apply(calculate_style_match, axis=1)
        
        # Department Relevance
        dept_module_relevance = {
            'IT': ['M10', 'M11', 'M12', 'M13', 'M14', 'M15'],
            'Compliance': ['M1', 'M2', 'M3', 'M4', 'M5', 'M24', 'M25'],
            'Risk': ['M6', 'M7', 'M8', 'M9', 'M16', 'M17'],
            'Corporate Banking': ['M18', 'M19', 'M20', 'M21'],
            'Retail Banking': ['M22', 'M23'],
            'HR': ['M24', 'M25']
        }
        
        def calculate_dept_relevance(row):
            relevant_modules = dept_module_relevance.get(row['department'], [])
            module_id = row['training_module_id']
            return 1.0 if module_id in relevant_modules else 0.3
        
        self.scored_df['department_relevance'] = self.scored_df.apply(calculate_dept_relevance, axis=1)
        
        # Module Quality
        self.scored_df['module_quality'] = (
            (self.scored_df['module_avg_rating'] / 5.0) * 0.6 +
            (self.scored_df['module_completion_rate']) * 0.4
        )
        
        # Time Efficiency
        def calculate_time_efficiency(row):
            optimal_min, optimal_max = 30, 60
            avg_time = row['module_avg_time']
            
            if pd.isna(avg_time):
                return 0.5
            
            if avg_time <= optimal_min:
                return avg_time / optimal_min
            elif optimal_min < avg_time <= optimal_max:
                return 1.0
            else:
                return max(0.1, 1 - (avg_time - optimal_max) / optimal_max)
        
        self.scored_df['time_efficiency'] = self.scored_df.apply(calculate_time_efficiency, axis=1)
        
        # Employee Engagement
        self.scored_df['employee_engagement'] = self.scored_df['employee_completion_rate']
        
        # Peer Popularity
        max_attempts = self.scored_df['module_attempt_count'].max()
        self.scored_df['peer_popularity'] = self.scored_df['module_attempt_count'] / max_attempts
        
        return self.scored_df
    
    def generate_persona_recommendations(self, top_n=5):
        """
        Generate top recommendations for each persona
        """
        print("Step 4: Generating top recommendations for each persona...")
        
        # Get unique modules
        unique_modules = self.scored_df[[
            'training_module_id', 'module_name', 'module_type', 
            'module_avg_rating', 'module_completion_rate', 'module_avg_time'
        ]].drop_duplicates()
        
        for persona_name in self.personas.keys():
            score_column = f'recommendation_score_{persona_name.replace(" ", "_").lower()}'
            
            # Get average scores for each module across all employees
            module_scores = self.scored_df.groupby('training_module_id')[score_column].mean().reset_index()
            
            # Merge with module details
            persona_recs = module_scores.merge(unique_modules, on='training_module_id')
            
            # Get top N recommendations
            top_recommendations = persona_recs.nlargest(top_n, score_column)
            
            self.persona_recommendations[persona_name] = top_recommendations
            
            print(f"   ✅ {persona_name}: {len(top_recommendations)} recommendations generated")
        
        return self.persona_recommendations
    
    def create_persona_recommendation_report(self):
        """
        Create a comprehensive report of persona recommendations
        """
        print("Step 5: Creating persona recommendation report...")
        
        report_content = "# Learner Persona Recommendation Report\n\n"
        report_content += f"*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
        
        for persona_name, recommendations in self.persona_recommendations.items():
            persona_info = self.personas[persona_name]
            
            report_content += f"## 🎯 {persona_name}\n\n"
            report_content += f"**Description**: {persona_info['description']}\n\n"
            report_content += f"**Key Characteristics**: {', '.join(persona_info['characteristics'])}\n\n"
            report_content += f"**Preferred Formats**: {', '.join(persona_info['preferred_formats'])}\n\n"
            report_content += f"**Optimal Duration**: {persona_info['optimal_duration']}\n\n"
            
            report_content += "### Top Recommended Modules\n\n"
            report_content += "| Module | Type | Duration | Rating | Completion | Score |\n"
            report_content += "|--------|------|----------|--------|------------|-------|\n"
            
            for _, rec in recommendations.iterrows():
                duration = f"{rec['module_avg_time']:.0f}m" if not pd.isna(rec['module_avg_time']) else "N/A"
                rating = f"{rec['module_avg_rating']:.1f}/5" if not pd.isna(rec['module_avg_rating']) else "N/A"
                completion = f"{rec['module_completion_rate']:.1%}" if not pd.isna(rec['module_completion_rate']) else "N/A"
                score = f"{rec.iloc[1]:.1f}"
                
                report_content += f"| {rec['module_name']} | {rec['module_type']} | {duration} | {rating} | {completion} | {score} |\n"
            
            report_content += "\n"
            
            # Add reasoning
            report_content += "**Why these recommendations work well**:\n"
            report_content += "- " + "\n- ".join(self._get_recommendation_reasoning(persona_name, recommendations)) + "\n\n"
            
            report_content += "---\n\n"
        
        # Save report
        with open('persona_recommendation_report.md', 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print("✅ Persona recommendation report saved as 'persona_recommendation_report.md'")
        
        return report_content
    
    def _get_recommendation_reasoning(self, persona_name, recommendations):
        """
        Generate reasoning for why recommendations work for each persona
        """
        reasoning_map = {
            'Strategic Achiever': [
                "High completion rates ensure efficient learning",
                "Strong alignment with proven successful content",
                "Optimal duration matches focused learning patterns",
                "Quality ratings indicate effective knowledge transfer"
            ],
            'Engaged Explorer': [
                "Popular modules with peer validation",
                "Varied formats maintain engagement and curiosity",
                "Moderate duration allows exploration without overwhelm",
                "Proven success rates build confidence"
            ],
            'Selective Specialist': [
                "Department-relevant content aligns with expertise",
                "Higher quality modules for deep skill development",
                "Longer durations support comprehensive learning",
                "Specialized focus matches targeted learning goals"
            ],
            'Compliance Completer': [
                "Mandatory and regulatory-focused content",
                "Practical, job-applicable modules",
                "Proven completion rates indicate achievable goals",
                "Structured format supports task-oriented learning"
            ],
            'Struggling Newcomer': [
                "High completion rates build early success",
                "Shorter durations prevent overwhelm",
                "Foundational content addresses skill gaps",
                "Proven quality ensures effective learning"
            ]
        }
        
        return reasoning_map.get(persona_name, ["Well-rounded content matching learning patterns"])
    
    def create_visual_comparison(self):
        """
        Create visual comparison of recommendations across personas
        """
        print("Step 6: Creating visual comparison...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        personas_list = list(self.persona_recommendations.keys())
        
        for i, persona_name in enumerate(personas_list):
            if i < len(axes):
                recommendations = self.persona_recommendations[persona_name]
                
                # Create horizontal bar chart
                y_pos = np.arange(len(recommendations))
                scores = recommendations.iloc[:, 1].values
                modules = recommendations['module_name'].str.replace('Module ', '').values
                
                axes[i].barh(y_pos, scores, color=plt.cm.Set3(i / len(personas_list)), alpha=0.7)
                axes[i].set_yticks(y_pos)
                axes[i].set_yticklabels(modules)
                axes[i].set_xlabel('Recommendation Score')
                axes[i].set_title(f'{persona_name}\nTop Recommendations', fontsize=10, fontweight='bold')
                axes[i].grid(True, alpha=0.3, axis='x')
                
                # Add score labels
                for j, score in enumerate(scores):
                    axes[i].text(score + 1, j, f'{score:.1f}', va='center', fontsize=8)
        
        # Remove empty subplots
        for i in range(len(personas_list), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.savefig('persona_recommendation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visual comparison saved as 'persona_recommendation_comparison.png'")
    
    def generate_sample_outputs(self):
        """
        Generate sample outputs for submission
        """
        print("Step 7: Generating sample outputs...")
        
        # Create sample output file
        sample_output = "# Sample Output: Top Recommended Modules for Learner Personas\n\n"
        sample_output += "This document shows the top 5 recommended modules for each of the 5 key learner personas.\n\n"
        
        for persona_name, recommendations in self.persona_recommendations.items():
            sample_output += f"## {persona_name}\n\n"
            sample_output += f"**Persona Type**: {self.personas[persona_name]['description']}\n\n"
            
            sample_output += "| Rank | Module | Type | Score | Key Features |\n"
            sample_output += "|------|--------|------|-------|--------------|\n"
            
            for rank, (_, rec) in enumerate(recommendations.iterrows(), 1):
                score_column = f'recommendation_score_{persona_name.replace(" ", "_").lower()}'
                score = rec[score_column] if score_column in rec else rec.iloc[1]
                
                features = []
                if rec['module_avg_rating'] >= 4.0:
                    features.append("High Ratings")
                if rec['module_completion_rate'] >= 0.7:
                    features.append("High Completion")
                if rec['module_type'] in self.personas[persona_name]['preferred_formats']:
                    features.append("Preferred Format")
                if not pd.isna(rec['module_avg_time']) and rec['module_avg_time'] <= 60:
                    features.append("Time Efficient")
                
                feature_str = ", ".join(features[:2])  # Show top 2 features
                
                sample_output += f"| {rank} | {rec['module_name']} | {rec['module_type']} | {score:.1f} | {feature_str} |\n"
            
            sample_output += "\n"
            
        # Save sample output
        with open('sample_persona_recommendations.md', 'w') as f:
            f.write(sample_output)
        
        print("✅ Sample outputs saved as 'sample_persona_recommendations.md'")
        
        return sample_output
    
    def run_complete_pipeline(self):
        """
        Run the complete persona recommendation pipeline
        """
        print("=" * 70)
        print("LEARNER PERSONA RECOMMENDATION GENERATOR")
        print("=" * 70)
        print()
        
        self.calculate_persona_scores()
        self.define_persona_profiles()
        self.calculate_persona_specific_scores()
        self.generate_persona_recommendations()
        self.create_persona_recommendation_report()
        self.create_visual_comparison()
        self.generate_sample_outputs()
        
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("\nGenerated Files:")
        print("  - persona_recommendation_report.md (Comprehensive report)")
        print("  - sample_persona_recommendations.md (Submission-ready sample)")
        print("  - persona_recommendation_comparison.png (Visual comparison)")
        print("  - learning_data_with_persona_scores.csv (Enhanced dataset)")
        
        # Save enhanced dataset
        self.scored_df.to_csv('learning_data_with_persona_scores.csv', index=False)
        print("  - learning_data_with_persona_scores.csv (Enhanced dataset)")

