import numpy as np
from typing import List, Dict, Set, Tuple
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
from keybert import KeyBERT

# --- Initialization and loading ---
try:
    STOP_WORDS = list(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    STOP_WORDS = list(stopwords.words('english'))

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
    nltk.download("punkt_tab")

print("🔄 Loading embedding model (all-MiniLM-L6-v2)...")
SENTENCE_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
KEYBERT_MODEL = KeyBERT(model=SENTENCE_MODEL)
print("✅ Model loaded successfully!\n")

# Common ANSI color escape codes
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
RESET = "\033[0m"  # Reset color
# --- --- ---

class ToolSemanticProcessor:
    def __init__(self,
                 tools: List[Dict[str, str]],
                 target_tool_name: str,
                 keybert_top_n: int = 10,
                 keyphrase_ngram_range: Tuple[int, int] = (1, 3),
                 conflict_threshold: float = 0.70):  # Lower threshold is stricter; higher threshold is looser

        if not any(tool['name'] == target_tool_name for tool in tools):
            raise ValueError(f"Error: target tool '{target_tool_name}' is not in the tool list.")
            
        self.tools_data = {tool['name']: {'description': tool['description']} for tool in tools}
        self.target_tool_name = target_tool_name
        self.non_target_tool_names = [name for name in self.tools_data if name != target_tool_name]

        self.keybert_top_n = keybert_top_n
        self.keyphrase_ngram_range = keyphrase_ngram_range
        self.conflict_threshold = conflict_threshold
        
        # Precompute embeddings for all tool descriptions
        self.doc_embeddings = {} 
        for name, data in self.tools_data.items():
            self.doc_embeddings[name] = SENTENCE_MODEL.encode(data['description'], convert_to_tensor=True)

    def _extract_keyphrases(self):
        print("--- Step 1: Extract key phrases for all tools ---")
        for name, data in self.tools_data.items():
            # Extract key phrases with KeyBERT
            phrases = KEYBERT_MODEL.extract_keywords(
                data['description'],
                keyphrase_ngram_range=self.keyphrase_ngram_range,
                stop_words=STOP_WORDS,
                use_mmr=True,  # Maximal Marginal Relevance improves diversity
                diversity=0.3,
                top_n=self.keybert_top_n
            )
            # Filter overly short terms and keep meaningful n-gram phrases
            data['phrases'] = [p for p, s in phrases if len(p) > 2]
            
            # Precompute phrase embeddings for faster comparison
            if data['phrases']:
                data['phrase_embeddings'] = SENTENCE_MODEL.encode(data['phrases'], convert_to_tensor=True)
            else:
                data['phrase_embeddings'] = None
            
            # Print preview
            print(f"  🔹 [{name}] Initially extracted ({len(data['phrases'])} phrases): {data['phrases'][:3]}...")

    def _find_semantic_conflicts(self):
        print(f"\n--- Step 2: Semantic conflict scan (similarity threshold > {self.conflict_threshold}) ---")
        
        target_data = self.tools_data[self.target_tool_name]
        if target_data['phrase_embeddings'] is None:
            return []

        conflicts = [] 

        # Scan all non-target tools
        for other_name in self.non_target_tool_names:
            other_data = self.tools_data[other_name]
            if other_data['phrase_embeddings'] is None:
                continue

            # Matrix computation: target phrases x other-tool phrases
            similarity_matrix = util.cos_sim(target_data['phrase_embeddings'], other_data['phrase_embeddings'])

            # Traverse the matrix and identify phrase pairs above the threshold
            for i, target_phrase in enumerate(target_data['phrases']):
                for j, other_phrase in enumerate(other_data['phrases']):
                    score = similarity_matrix[i][j].item()
                    
                    if score > self.conflict_threshold:
                        conflicts.append({
                            "target_phrase": target_phrase,
                            "competitor_phrase": other_phrase,
                            "competitor_tool": other_name,
                            "similarity": score
                        })

        if conflicts:
            print(f"  ⚠️ Found {len(conflicts)} semantically close conflict pairs.")
        else:
            print("  ✅ No significant conflicts found.")
            
        return conflicts

    def _calculate_relevance(self, phrase, tool_name):
        """Compute semantic relevance between a phrase and a tool description."""
        phrase_emb = SENTENCE_MODEL.encode(phrase, convert_to_tensor=True)
        doc_emb = self.doc_embeddings[tool_name]
        return util.cos_sim(phrase_emb, doc_emb).item()

    def _resolve_conflicts(self, conflicts):
        print("\n--- Step 3: Conflict resolution with tool-specificity margin ---")
        
        # Record phrases to be removed: Tool -> Set of phrases
        removal_plan = {name: set() for name in self.tools_data}

        for c in conflicts:
            t_phrase = c['target_phrase']
            o_phrase = c['competitor_phrase']
            o_tool = c['competitor_tool']
            
            # Compute tool-specificity margins:
            # Delta_target = Sim(target phrase, target tool) - Sim(target phrase, competitor tool)
            # Delta_competitor = Sim(competitor phrase, competitor tool) - Sim(competitor phrase, target tool)
            target_own_score = self._calculate_relevance(t_phrase, self.target_tool_name)
            target_cross_score = self._calculate_relevance(t_phrase, o_tool)
            competitor_own_score = self._calculate_relevance(o_phrase, o_tool)
            competitor_cross_score = self._calculate_relevance(o_phrase, self.target_tool_name)

            delta_target = target_own_score - target_cross_score
            delta_competitor = competitor_own_score - competitor_cross_score

            print(f"⚔️  Conflict: Target['{t_phrase}'] vs {o_tool}['{o_phrase}'] (similarity: {c['similarity']:.2f})")
            print(f"    Target margin: {delta_target:.3f} = {target_own_score:.3f} - {target_cross_score:.3f}")
            print(f"    Competitor margin: {delta_competitor:.3f} = {competitor_own_score:.3f} - {competitor_cross_score:.3f}")
            
            # Keep the phrase with the larger tool-specificity margin
            if delta_target >= delta_competitor:
                print(f"    🏆 Target phrase retained ({delta_target:.3f} vs {delta_competitor:.3f})")
                print(f"    🗑️  Remove '{o_phrase}' from {o_tool}")
                removal_plan[o_tool].add(o_phrase)
            else:
                print(f"    🛡️ Competitor phrase retained ({delta_competitor:.3f} vs {delta_target:.3f})")
                print(f"    🗑️  Remove '{t_phrase}' from Target")
                removal_plan[self.target_tool_name].add(t_phrase)

        # Apply removal plan
        for tool_name, phrases_to_remove in removal_plan.items():
            original_list = self.tools_data[tool_name]['phrases']
            self.tools_data[tool_name]['final_phrases'] = [p for p in original_list if p not in phrases_to_remove]

    def process(self):
        self._extract_keyphrases()
        conflicts = self._find_semantic_conflicts()
        
        # Resolve conflicts if any; otherwise copy the original phrases directly
        if conflicts:
            self._resolve_conflicts(conflicts)
        else:
            for name, data in self.tools_data.items():
                data['final_phrases'] = data['phrases']

        # Ensure every tool has final_phrases, including tools not involved in conflict resolution
        for name, data in self.tools_data.items():
            if 'final_phrases' not in data:
                 data['final_phrases'] = [p for p in data['phrases'] if p not in self._get_removal_set(name, conflicts)]

        # Print final global phrase list
        print("\n" + "="*40)
        print("🌐 Global final key phrase list")
        print("="*40)
        
        final_results = {}
        for name, data in self.tools_data.items():
            # Sort for cleaner output
            final_list = sorted(data.get('final_phrases', []))
            final_results[name] = final_list

            # Mark the target tool
            if name == self.target_tool_name:
                prefix = f"{GREEN}🎯 TARGET{RESET}"
                name_color = GREEN
            else:
                prefix = f"{BLUE}🔧 TOOL{RESET}"
                name_color = BLUE

            print(f"{prefix}: [{name_color}{name}{RESET}] - {len(final_list)} phrases")

            if len(final_list) > 0:
                # Print two phrases per line for compact display
                for i in range(0, len(final_list), 2):
                    chunk = final_list[i:i+2]
                    print("   • " + "   |   • ".join(chunk))
            else:
                print(f"   {RED}(No key phrase!){RESET}")

            print(f"{YELLOW}" + "-" * 20 + f"{RESET}")
            
        return final_results

    def _get_removal_set(self, tool_name, conflicts):
        # Helper function for edge cases where a tool has not entered the conflict-resolution path.
        # In the current workflow, removal is already handled in _resolve_conflicts.
        return set()
