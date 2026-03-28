"""
metrics.py  —  RAG Evaluation Metrics (Powered by Ragas)

Implements advanced LLM-assisted evaluation using the `ragas` library.
This replaces the old lexical-based approximations with robust semantic metrics.
"""

from __future__ import annotations
from typing import List, Dict, Optional, Set
import pandas as pd
from datasets import Dataset

# Ragas metrics
from ragas import evaluate as ragas_evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# LangChain components
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os

# Ensure keys are loaded
load_dotenv()


class RAGEvaluator:
    """
    Evaluates a complete RAG run (retrieval + generation) for one or more queries
    using the Ragas framework.
    """

    def __init__(self, metrics: Optional[list] = None):
        """
        Initialize the evaluator with target metrics. 
        Defaults to Faithfulness, Answer Relevancy, Context Precision, Context Recall.
        Note: Ragas relies on OpenAI via environment variables (OPENAI_API_KEY).
        """
        self.metrics = metrics or [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]
        
        # Load environment variables for model names
        self.eval_model = os.getenv("RAGAS_EVAL_MODEL", "gpt-4o-mini")
        self.hf_embed_model = os.getenv("RAGAS_EVAL_HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize and cache LLM & Embeddings for Ragas
        print(f"[Evaluator] Caching LLM: {self.eval_model}, HF Embeddings: {self.hf_embed_model}")
        
        llm = ChatOpenAI(
            model=self.eval_model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0
        )
        embeddings = HuggingFaceEmbeddings(model_name=self.hf_embed_model)
        
        self.ragas_llm = LangchainLLMWrapper(llm)
        self.ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: List[dict],
        answer: str,
        relevant_uris: Optional[Set[str]] = None,
        reference_answer: str = "",
        k: int = 10,
    ) -> Dict[str, float]:
        """
        Compute Ragas metrics for a single QA instance.
        """
        res_batch = self.evaluate_batch([{
            "query": query,
            "retrieved_chunks": retrieved_chunks[:k],
            "answer": answer,
            "reference_answer": reference_answer,
            "relevant_uris": relevant_uris
        }])
        return res_batch.get("average", {})

    def evaluate_batch(
        self,
        instances: List[dict],
        k: int = 10,
    ) -> Dict[str, any]:
        """
        Ragas evaluate expects a Hugging Face Dataset with columns:
        - question (list[str])
        - answer (list[str])
        - contexts (list[list[str]])
        - ground_truth (list[str]) (optional depending on metrics)
        """
        if not instances:
            return {}

        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": []
        }

        for inst in instances:
            data["question"].append(inst.get("query", ""))
            data["answer"].append(inst.get("answer", ""))
            
            # Ragas expects contexts as lists of strings
            chunks = inst.get("retrieved_chunks", [])[:k]
            ctx_texts = [c.get("text", "") for c in chunks]
            data["contexts"].append(ctx_texts)
            
            # Context Recall and some other metrics require ground_truth
            data["ground_truth"].append(inst.get("reference_answer", ""))

        dataset = Dataset.from_dict(data)

        # Run Ragas evaluation
        print(f"[Evaluator] Running Ragas evaluation on {len(instances)} instance(s)...")
        try:
            result = ragas_evaluate(
                dataset, 
                metrics=self.metrics,
                llm=self.ragas_llm,
                embeddings=self.ragas_embeddings
            )
            # Ragas returns a Result or EvaluationResult object. 
            # We want the aggregated (mean) scores.
            if hasattr(result, "items"):
                # Standard for recent Ragas Result objects
                results_dict = result
            elif hasattr(result, "to_pandas"):
                # Compatible with EvaluationResult/Dataset-like results
                # Ensure we only mean numeric columns (the scores)
                results_dict = result.to_pandas().mean(numeric_only=True).to_dict()
            else:
                # Fallback to dict conversion
                try:
                    results_dict = dict(result)
                except:
                    print(f"[Evaluator] Warning: Could not parse results as dict. Type: {type(result)}")
                    results_dict = {}

            # Standard aggregated metrics
            aggregated = {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in results_dict.items()}
            
            # Individual per-instance scores
            individual_scores = []
            if hasattr(result, "scores"):
                # result.scores is typically a Dataset or list of dicts
                scores_data = result.scores
                if hasattr(scores_data, "to_list"):
                    individual_scores = scores_data.to_list()
                else:
                    individual_scores = list(scores_data)

            return {
                "average": aggregated,
                "scores": individual_scores
            }
        except Exception as e:
            print(f"[Evaluator] Ragas evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            return {"average": {}, "scores": []}

    @staticmethod
    def print_results(metrics: Dict[str, float], title: str = "Ragas Evaluation Results") -> None:
        """Pretty-print a metrics dict."""
        print(f"\n{'='*50}")
        print(f"  {title}")
        print(f"{'='*50}")
        for metric, val in metrics.items():
            # Formatting metric name to title case
            name = metric.replace('_', ' ').title()
            print(f"  {name:<25} {val:.4f}")
        print(f"{'='*50}\n")

