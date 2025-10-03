# # import json
# # import logging
# # import numpy as np
# # from sklearn.feature_extraction.text import TfidfVectorizer
# # from sklearn.metrics.pairwise import cosine_similarity
# # from langchain_ollama import ChatOllama
# # from langchain_core.prompts import ChatPromptTemplate
# # from langchain_core.output_parsers import StrOutputParser
# #
# # logger = logging.getLogger(__name__)
# #
# # class ProfileMatcher:
# #     def __init__(self):
# #         # TF–IDF pour pré-sélectionner top candidates
# #         self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
# #
# #         # LLM pour affiner le matching qualitatif
# #         self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
# #
# #         # Prompt template : system + human
# #         self.llm_prompt = ChatPromptTemplate.from_messages([
# #             ("system", """
# # Vous êtes un expert en matching professionnel.
# # Pour chaque profil candidat, donnez :
# # - un "score" de 0 à 100,
# # - une liste "reasons" de 3 raisons spécifiques,
# # - une analyse détaillée "fit_analysis".
# # """),
# #             ("human", """
# # Besoin à matcher :
# # - Type : {need_type}
# # - Description : {description}
# # - Industrie : {industry}
# # - Compétences recherchées : {skills}
# #
# # Profil demandeur (JSON brut) :
# # {user_profile}
# #
# # Profil candidat (JSON brut) :
# # {candidate_profile}
# #
# # **Répondez UNIQUEMENT** avec un objet JSON de la forme :
# # {{
# #   "score": <int 0–100>,
# #   "reasons": ["raison1", "raison2", "raison3"],
# #   "fit_analysis": "texte explicatif"
# # }}
# # """)
# #         ])
# #
# #     def _profile_to_text(self, profile):
# #         """
# #         Convertit un LinkedInProfile en texte brut pour TF–IDF.
# #         Gère les champs sous forme de dict/list.
# #         """
# #         parts = []
# #
# #         # Nom et titre
# #         if profile.name:
# #             parts.append(profile.name)
# #         if profile.headline:
# #             parts.append(profile.headline)
# #         if profile.about:
# #             parts.append(profile.about)
# #
# #         # Experience: concatène designation + company_name
# #         exp_texts = []
# #         for exp in profile.experience or []:
# #             des = exp.get('designation') or exp.get('title') or ''
# #             comp = exp.get('company_name') or exp.get('company') or ''
# #             exp_texts.append(f"{des} {comp}".strip())
# #         if exp_texts:
# #             parts.append(" ".join(exp_texts))
# #
# #         # Education: concatène degree + college
# #         edu_texts = []
# #         for edu in profile.education or []:
# #             deg = edu.get('degree') or ''
# #             col = edu.get('college') or edu.get('institution') or ''
# #             edu_texts.append(f"{deg} {col}".strip())
# #         if edu_texts:
# #             parts.append(" ".join(edu_texts))
# #
# #         # Skills: gère strings ou dicts
# #         skill_texts = []
# #         for s in profile.skills or []:
# #             if isinstance(s, str):
# #                 skill_texts.append(s)
# #             elif isinstance(s, dict):
# #                 # attend un champ 'name' sinon stringify
# #                 skill_texts.append(s.get('name', ''))
# #         if skill_texts:
# #             parts.append(" ".join(skill_texts))
# #
# #         # Concaténation finale
# #         return " ".join(p for p in parts if p)
# #
# #     def find_matches(self, user_profile, need, all_profiles, top_n=5):
# #         """
# #         1) TF–IDF pour pré-sélection.
# #         2) Pour chaque candidat, LLM score + raisons.
# #         3) Retourne top_n triés par score.
# #         """
# #         try:
# #             # 1) Vector preselection
# #             candidates = self._vector_preselect(
# #                 user_profile, need, list(all_profiles), top_n * 3
# #             )
# #
# #             # 2) Matching qualitatif via LLM
# #             chain = self.llm_prompt | self.llm | StrOutputParser()
# #             matches = []
# #
# #             for cand in candidates:
# #                 response = chain.invoke({
# #                     "need_type":         need.get_need_type_display(),
# #                     "description":       need.description,
# #                     "industry":          need.industry,
# #                     "skills":            ", ".join(need.skills_needed),
# #                     "user_profile":      json.dumps(user_profile.raw_data, ensure_ascii=False, indent=2),
# #                     "candidate_profile": json.dumps(cand.raw_data,       ensure_ascii=False, indent=2),
# #                 })
# #
# #                 try:
# #                     doc = json.loads(response)
# #                     matches.append({
# #                         "profile":  cand,
# #                         "score":    doc["score"],
# #                         "reasons":  doc["reasons"],
# #                         "analysis": doc.get("fit_analysis", "")
# #                     })
# #                 except json.JSONDecodeError:
# #                     logger.error("LLM response non JSON pour %s : %s", cand.name, response)
# #
# #             # 3) Trier par score et limiter
# #             matches.sort(key=lambda x: x["score"], reverse=True)
# #             return matches[:top_n]
# #
# #         except Exception:
# #             logger.exception("Erreur find_matches")
# #             return []
# #
# #     def _vector_preselect(self, user_profile, need, profiles, n):
# #         """
# #         Pré-sélection par similarité cosinus sur TF–IDF.
# #         """
# #         if not profiles or n <= 0:
# #             return []
# #
# #         # Texte combiné (profil + besoin)
# #         user_text = self._profile_to_text(user_profile) + " " + need.description.lower()
# #         cand_texts = [self._profile_to_text(p) for p in profiles]
# #
# #         try:
# #             matrix = self.vectorizer.fit_transform([user_text] + cand_texts)
# #             sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
# #             n = min(n, len(sims))
# #             # Sélection des indices des top-n similarités
# #             top_idx = np.argpartition(sims, -n)[-n:]
# #             return [profiles[i] for i in top_idx]
# #         except Exception:
# #             logger.exception("Vector preselection failed")
# #             return profiles[:n]
#
# # profiles/matching.py
#
# import json
# import logging
# import numpy as np
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
#
# logger = logging.getLogger(__name__)
#
# class ProfileMatcher:
#     def __init__(self):
#         # TF–IDF pour pré-sélectionner top candidates
#         self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
#
#         # LLM pour affiner le matching qualitatif
#         self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#
#         # Prompt template : system + human
#         self.llm_prompt = ChatPromptTemplate.from_messages([
#             ("system", """
# Vous êtes un expert en matching professionnel.
# Pour chaque profil candidat, donnez :
# - un "score" de 0 à 100,
# - une liste "reasons" de 3 raisons spécifiques,
# - une analyse détaillée "fit_analysis".
# """),
#             ("human", """
# Besoin à matcher :
# - Type : {need_type}
# - Description : {description}
# - Industrie : {industry}
# - Compétences recherchées : {skills}
#
# Profil demandeur (JSON brut) :
# {user_profile}
#
# Profil candidat (JSON brut) :
# {candidate_profile}
#
# **Répondez UNIQUEMENT** avec un objet JSON de la forme :
# {{
#   "score": <int 0–100>,
#   "reasons": ["raison1", "raison2", "raison3"],
#   "fit_analysis": "texte explicatif"
# }}
# """)
#         ])
#
#     def _profile_to_text(self, profile):
#         """
#         Transforme tout le raw_data en texte brut (JSON sérialisé) pour le TF–IDF.
#         """
#         try:
#             # profile.raw_data est un dict
#             return json.dumps(profile.raw_data, ensure_ascii=False)
#         except Exception:
#             # fallback
#             return str(profile.raw_data)
#
#     def find_matches(self, user_profile, need, all_profiles, top_n=5):
#         """
#         1) TF–IDF pour pré-sélection.
#         2) Pour chaque candidat, LLM score + raisons.
#         3) Retourne top_n triés par score.
#         """
#         try:
#             # 1) Pré-sélection vectorielle
#             candidates = self._vector_preselect(
#                 user_profile, need, list(all_profiles), top_n * 3
#             )
#
#             # 2) Qualitative matching with LLM
#             chain = self.llm_prompt | self.llm | StrOutputParser()
#             matches = []
#
#             for cand in candidates:
#                 response = chain.invoke({
#                     "need_type":        need.get_need_type_display(),
#                     "description":      need.description,
#                     "industry":         need.industry,
#                     "skills":           ", ".join(need.skills_needed),
#                     "user_profile":     json.dumps(user_profile.raw_data, ensure_ascii=False, indent=2),
#                     "candidate_profile":json.dumps(cand.raw_data, ensure_ascii=False, indent=2),
#                 })
#
#                 try:
#                     doc = json.loads(response)
#                     matches.append({
#                         "profile":  cand,
#                         "score":    doc["score"],
#                         "reasons":  doc["reasons"],
#                         "analysis": doc.get("fit_analysis", "")
#                     })
#                 except json.JSONDecodeError:
#                     logger.error("LLM response non JSON pour %s : %s", cand.profile_url, response)
#
#             # 3) Trier et limiter
#             matches.sort(key=lambda x: x["score"], reverse=True)
#             return matches[:top_n]
#
#         except Exception as e:
#             logger.exception("Erreur find_matches")
#             return []
#
#     def _vector_preselect(self, user_profile, need, profiles, n):
#         """
#         Pré-sélection par similarité cosinus sur TF–IDF.
#         """
#         if not profiles or n <= 0:
#             return []
#
#         # Texte combiné (profil + besoin)
#         user_text = self._profile_to_text(user_profile) + " " + need.description.lower()
#         cand_texts = [self._profile_to_text(p) for p in profiles]
#
#         try:
#             matrix = self.vectorizer.fit_transform([user_text] + cand_texts)
#             sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
#             n = min(n, len(sims))
#             top_idx = np.argpartition(sims, -n)[-n:]
#             return [profiles[i] for i in top_idx]
#         except Exception:
#             logger.exception("Vector preselection failed")
#             return profiles[:n]





import json
import logging

logger = logging.getLogger(__name__)

class ProfileMatcher:

    def __init__(self):
        from langchain_ollama import ChatOllama
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
        self.chain = ChatPromptTemplate.from_messages([
            ("system", "You are a professional recruiter. Return only a JSON object with keys: score, reasons, fit_analysis."),
            ("human", "{input}")
        ]) | self.llm | StrOutputParser()

    def find_matches(self, profile, need, candidates, top_n=5):
        results = []

        for candidate in candidates:
            prompt = self._build_prompt(profile, candidate, need)

            try:
                raw_output = self.chain.invoke({"input": prompt})
                logger.debug(f"LLM raw output for {candidate.name}:\n{raw_output}")

                # Sécurité JSON
                match_data = json.loads(raw_output)

                results.append({
                    "profile": candidate,
                    "score": float(match_data.get("score", 0)),
                    "reasons": match_data.get("reasons", []),
                    "fit_analysis": match_data.get("fit_analysis", ""),
                })

            except json.JSONDecodeError:
                logger.warning(f"LLM response non JSON pour {candidate.profile_url} : {raw_output}")
                continue

            except Exception as e:
                logger.error(f"Erreur dans l'analyse du profil {candidate.name} : {str(e)}")
                continue

        # Tri par score
        results = sorted(results, key=lambda x: x["score"], reverse=True)
        return results[:top_n]

    def _build_prompt(self, seeker, candidate, need):
        return f"""
Compare the following two LinkedIn profiles and the expressed need.
Return ONLY a JSON object with fields: score (0-100), reasons (list), fit_analysis (string).

Need: {need.description}
Required skills: {', '.join(need.skills_needed)}

Seeker Profile:
Name: {seeker.name}
Headline: {seeker.headline}
About: {seeker.about}

Candidate Profile:
Name: {candidate.name}
Headline: {candidate.headline}
About: {candidate.about}
"""
