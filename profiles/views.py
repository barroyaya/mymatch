import base64
import io
import os
import json
import logging
import re
import time
import threading
import signal
import atexit
import psutil
from typing import Dict, Any, List, Optional, Tuple
from urllib.parse import quote_plus
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect, get_object_or_404
from django.core.exceptions import ValidationError
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth import login
from django.http import HttpResponse
from django.views.decorators.http import require_GET
from django.urls import reverse
from django.utils.safestring import mark_safe

from bs4 import BeautifulSoup
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests
import math

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    WebDriverException, TimeoutException,
    SessionNotCreatedException, NoSuchElementException
)

from langchain_ollama import ChatOllama
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate
)
from langchain_core.output_parsers import StrOutputParser

from .models import LinkedInProfile, UserNeed, Match
from .matching import ProfileMatcher

logger = logging.getLogger(__name__)
matcher = ProfileMatcher()


# =============================================================================
# GESTIONNAIRE CHROME ROBUSTE
# =============================================================================

class ChromeProcessManager:
    """Gestionnaire Chrome avec nettoyage automatique"""

    def __init__(self):
        self.active_pids = set()
        self.cleanup_registered = False

    def register_cleanup(self):
        if not self.cleanup_registered:
            atexit.register(self.cleanup_all_chrome)
            try:
                signal.signal(signal.SIGTERM, self._signal_handler)
                signal.signal(signal.SIGINT, self._signal_handler)
            except (ValueError, OSError):
                pass
            self.cleanup_registered = True

    def _signal_handler(self, signum, frame):
        logger.info(f"Signal {signum} reçu, nettoyage Chrome...")
        self.cleanup_all_chrome()

    def track_process(self, pid: int):
        if pid and isinstance(pid, int):
            self.active_pids.add(pid)

    def cleanup_all_chrome(self):
        try:
            # Nettoyage des PIDs suivis
            for pid in list(self.active_pids):
                self._terminate_process_safe(pid)

            # Nettoyage système
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                try:
                    proc_info = proc.info
                    name = proc_info.get('name', '') or ''
                    cmdline = proc_info.get('cmdline', []) or []

                    if not isinstance(cmdline, list):
                        cmdline = []

                    cmdline_str = ''
                    try:
                        cmdline_str = ' '.join(str(cmd) for cmd in cmdline if cmd).lower()
                    except:
                        cmdline_str = ''

                    if any(pattern in name.lower() for pattern in ['chrome', 'chromium', 'chromedriver']):
                        if '--user-data-dir' in cmdline_str or '--headless' in cmdline_str:
                            self._terminate_process_safe(proc.pid)

                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue

            self.active_pids.clear()

        except Exception as e:
            logger.error(f"Erreur nettoyage Chrome: {e}")

    def _terminate_process_safe(self, pid: int):
        try:
            if pid and isinstance(pid, int):
                proc = psutil.Process(pid)
                if proc.is_running():
                    proc.terminate()
                    proc.wait(timeout=5)
        except:
            pass


chrome_manager = ChromeProcessManager()
chrome_manager.register_cleanup()


# =============================================================================
# STRATÉGIES DE RECHERCHE LINKEDIN AVANCÉES
# =============================================================================

@dataclass
class SearchStrategy:
    name: str
    url_pattern: str
    max_results: int
    wait_time: int
    scroll_count: int
    description: str


class AdvancedSearchEngine:
    """Moteur de recherche LinkedIn multi-stratégies"""

    @staticmethod
    def get_search_strategies():
        return [
            SearchStrategy(
                name="general_keywords",
                url_pattern="https://www.linkedin.com/search/results/people/?keywords={query}",
                max_results=8,
                wait_time=4,
                scroll_count=3,
                description="Recherche générale par mots-clés"
            ),
            SearchStrategy(
                name="title_specific",
                url_pattern="https://www.linkedin.com/search/results/people/?title={query}",
                max_results=6,
                wait_time=3,
                scroll_count=2,
                description="Recherche par titre de poste"
            ),
            SearchStrategy(
                name="industry_filtered",
                url_pattern="https://www.linkedin.com/search/results/people/?keywords={query}&industryCompany=",
                max_results=7,
                wait_time=4,
                scroll_count=3,
                description="Recherche filtrée par industrie"
            ),
            SearchStrategy(
                name="network_extended",
                url_pattern="https://www.linkedin.com/search/results/people/?keywords={query}&network=%5B%22F%22%2C%22S%22%5D",
                max_results=5,
                wait_time=3,
                scroll_count=2,
                description="Recherche dans réseau étendu"
            ),
            SearchStrategy(
                name="recent_activity",
                url_pattern="https://www.linkedin.com/search/results/people/?keywords={query}&timeRange=r604800",
                max_results=4,
                wait_time=3,
                scroll_count=2,
                description="Activité récente (7 jours)"
            )
        ]

    @staticmethod
    def build_intelligent_queries(need, max_queries=6):
        """Génère des requêtes intelligentes basées sur le besoin"""
        queries = []

        # 1. Requête principale industrie + type
        if need.industry:
            industry_keywords = AdvancedSearchEngine._get_industry_keywords(need.industry)
            type_keywords = AdvancedSearchEngine._get_type_keywords(need.need_type)
            primary_query = " ".join(industry_keywords[:2] + type_keywords[:1])
            queries.append((primary_query, "primary"))

        # 2. Requête compétences techniques
        if need.skills_needed:
            tech_skills = [s for s in need.skills_needed if
                           AdvancedSearchEngine._is_technical_skill(s)]
            if tech_skills:
                queries.append((" ".join(tech_skills[:3]), "technical"))

        # 3. Requête compétences business
        if need.skills_needed:
            business_skills = [s for s in need.skills_needed if
                               AdvancedSearchEngine._is_business_skill(s)]
            if business_skills:
                queries.append((" ".join(business_skills[:3]), "business"))

        # 4. Requête niveau seniority
        seniority_terms = AdvancedSearchEngine._get_seniority_keywords(need.need_type)
        if seniority_terms:
            queries.append((" ".join(seniority_terms[:2]), "seniority"))

        # 5. Requête mots-clés description
        desc_keywords = AdvancedSearchEngine._extract_description_keywords(need.description)
        if desc_keywords:
            queries.append((" ".join(desc_keywords[:4]), "description"))

        # 6. Requête combinée optimale
        optimal_terms = []
        if need.industry:
            optimal_terms.extend(AdvancedSearchEngine._get_industry_keywords(need.industry)[:1])
        optimal_terms.extend(AdvancedSearchEngine._get_type_keywords(need.need_type)[:1])
        if need.skills_needed:
            optimal_terms.extend(need.skills_needed[:2])
        if optimal_terms:
            queries.append((" ".join(optimal_terms), "optimal"))

        # Déduplication
        unique_queries = []
        seen = set()
        for query, context in queries:
            if query not in seen:
                unique_queries.append((query, context))
                seen.add(query)

        return unique_queries[:max_queries]

    @staticmethod
    def _get_industry_keywords(industry):
        mapping = {
            'biotech': ['biotech', 'biotechnology', 'pharmaceutical', 'life sciences'],
            'fintech': ['fintech', 'financial technology', 'payments', 'blockchain'],
            'tech': ['technology', 'software', 'engineering', 'AI', 'machine learning'],
            'healthcare': ['healthcare', 'medical', 'clinical', 'pharmaceutical'],
            'consulting': ['consulting', 'strategy', 'management consulting'],
            'energy': ['energy', 'renewable', 'sustainability', 'clean tech'],
            'education': ['education', 'learning', 'academic', 'training'],
            'finance': ['finance', 'banking', 'investment', 'financial services'],
            'retail': ['retail', 'e-commerce', 'sales', 'consumer goods'],
            'manufacturing': ['manufacturing', 'production', 'supply chain']
        }
        return mapping.get(industry.lower(), [industry])

    @staticmethod
    def _get_type_keywords(need_type):
        mapping = {
            'COFOUNDER': ['founder', 'co-founder', 'entrepreneur', 'CEO', 'CTO'],
            'PARTNER': ['partner', 'director', 'manager', 'senior', 'lead'],
            'ADVISOR': ['advisor', 'consultant', 'expert', 'mentor'],
            'OTHER': ['professional', 'specialist', 'analyst']
        }
        return mapping.get(need_type, ['professional'])

    @staticmethod
    def _get_seniority_keywords(need_type):
        mapping = {
            'COFOUNDER': ['founder', 'executive', 'C-level'],
            'PARTNER': ['senior', 'principal', 'director'],
            'ADVISOR': ['expert', 'veteran', 'consultant'],
            'OTHER': ['experienced', 'skilled']
        }
        return mapping.get(need_type, [])

    @staticmethod
    def _is_technical_skill(skill):
        tech_indicators = ['python', 'java', 'ai', 'data', 'tech', 'software', 'engineering', 'dev']
        return any(indicator in skill.lower() for indicator in tech_indicators)

    @staticmethod
    def _is_business_skill(skill):
        business_indicators = ['management', 'strategy', 'marketing', 'sales', 'business', 'finance']
        return any(indicator in skill.lower() for indicator in business_indicators)

    @staticmethod
    def _extract_description_keywords(description):
        stop_words = {'need', 'looking', 'seeking', 'want', 'require', 'find', 'help', 'with', 'for', 'and', 'the',
                      'of', 'in', 'to', 'a', 'is'}
        words = re.findall(r'\b[a-zA-Z]{3,}\b', description.lower())
        return [w for w in words if w not in stop_words and len(w) >= 3][:8]


# =============================================================================
# EXTRACTEUR DE PROFILS AVANCÉ
# =============================================================================

class ProfileExtractor:
    """Extracteur de profils avec sélecteurs multiples et validation"""

    @staticmethod
    def extract_profile_urls(driver, max_urls=50):
        profile_urls = set()

        # Sélecteurs CSS optimisés
        selectors = [
            'a[href*="/in/"]:not([href*="/company/"]):not([href*="/school/"])',
            '.search-result__result-link[href*="/in/"]',
            '.entity-result__title-text a[href*="/in/"]',
            '.app-aware-link[href*="/in/"]'
        ]

        for selector in selectors:
            try:
                elements = driver.find_elements(By.CSS_SELECTOR, selector)
                for element in elements:
                    try:
                        url = element.get_attribute("href")
                        if url and ProfileExtractor._is_valid_profile_url(url):
                            profile_urls.add(url.split('?')[0])  # Nettoie les paramètres
                    except:
                        continue
            except:
                continue

        return list(profile_urls)[:max_urls]

    @staticmethod
    def _is_valid_profile_url(url):
        if not url or not isinstance(url, str):
            return False

        url = url.lower()

        if not url.startswith(('http://', 'https://')):
            return False

        if 'linkedin.com' not in url or '/in/' not in url:
            return False

        exclude_patterns = ['/company/', '/school/', '/groups/', '/events/', '/jobs/', '/posts/']
        return not any(pattern in url for pattern in exclude_patterns)

    @staticmethod
    def extract_profile_data(driver, url):
        try:
            driver.get(url)

            # Attente intelligente
            wait = WebDriverWait(driver, 15)
            wait.until(EC.presence_of_element_located((By.TAG_NAME, "main")))
            time.sleep(2)

            soup = BeautifulSoup(driver.page_source, "html.parser")

            profile_data = {
                "url": url,
                "name": ProfileExtractor._extract_name(soup),
                "headline": ProfileExtractor._extract_headline(soup),
                "location": ProfileExtractor._extract_location(soup),
                "about": ProfileExtractor._extract_about(soup),
                "avatar_url": ProfileExtractor._extract_avatar(soup),
                "quality_score": 0
            }

            # Calcul score qualité
            profile_data["quality_score"] = ProfileExtractor._calculate_quality_score(profile_data)

            return profile_data if ProfileExtractor._is_valid_profile_data(profile_data) else None

        except Exception as e:
            logger.error(f"Erreur extraction {url}: {e}")
            return None

    @staticmethod
    def _extract_name(soup):
        selectors = ["h1.text-heading-xlarge", "h1.pv-top-card--list", "main h1"]
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                name = element.get_text(strip=True)
                if name and 2 <= len(name) <= 100:
                    return re.sub(r'\s+', ' ', name)
        return ""

    @staticmethod
    def _extract_headline(soup):
        selectors = [".text-body-medium.break-words", ".pv-text-details__left-panel .text-body-medium"]
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                headline = element.get_text(strip=True)
                if headline and 5 <= len(headline) <= 500:
                    return headline
        return ""

    @staticmethod
    def _extract_location(soup):
        selectors = ["span.text-body-small.inline.t-black--light.break-words"]
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                location = element.get_text(strip=True)
                if location and 2 <= len(location) <= 100:
                    return location
        return ""

    @staticmethod
    def _extract_about(soup):
        selectors = ["section[data-section='summary']", ".pv-about-section"]
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                about = element.get_text(separator=" ", strip=True)
                if about and len(about) > 20:
                    return re.sub(r'\s+', ' ', about)[:2000]
        return ""

    @staticmethod
    def _extract_avatar(soup):
        selectors = ["img.pv-top-card-profile-picture__image", "img.evi-image"]
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                avatar_src = element.get("src") or element.get("data-delayed-url")
                if avatar_src and avatar_src.startswith("https"):
                    return avatar_src
        return ""

    @staticmethod
    def _calculate_quality_score(profile_data):
        score = 0
        if len(profile_data["name"]) > 5:
            score += 2
        if len(profile_data["headline"]) > 20:
            score += 3
        if len(profile_data["about"]) > 100:
            score += 3
        if profile_data["avatar_url"]:
            score += 1
        if profile_data["location"]:
            score += 1
        return score

    @staticmethod
    def _is_valid_profile_data(profile_data):
        return (
                profile_data["name"] and len(profile_data["name"]) >= 2 and
                profile_data["headline"] and len(profile_data["headline"]) >= 5 and
                profile_data["quality_score"] >= 3
        )


# =============================================================================
# SCRAPER LINKEDIN RÉVOLUTIONNAIRE
# =============================================================================

class AdvancedLinkedInScraper:
    """Scraper LinkedIn de nouvelle génération"""

    def __init__(self, force_new_session=False, retry_count=3):
        self.driver = None
        self.llm = None
        self.force_new_session = force_new_session
        self.retry_count = retry_count
        self.user_data_dir = os.path.join(settings.BASE_DIR, "linkedin_profile_advanced")
        self._init_llm()

    def _init_llm(self):
        try:
            self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral", timeout=30)
        except Exception as e:
            logger.warning(f"LLM non disponible: {e}")
            self.llm = None

    def search_profiles_revolutionary(self, need, max_profiles=20):
        """Recherche révolutionnaire multi-stratégies"""
        all_profiles = []

        try:
            self._init_driver()

            if not self._smart_login():
                logger.error("Connexion LinkedIn impossible")
                return []

            # Génération des requêtes
            queries = AdvancedSearchEngine.build_intelligent_queries(need)
            strategies = AdvancedSearchEngine.get_search_strategies()

            logger.info(f"Recherche avec {len(queries)} requêtes et {len(strategies)} stratégies")

            # Exécution des stratégies
            for query, context in queries:
                for strategy in strategies[:3]:  # Top 3 stratégies
                    try:
                        profiles = self._execute_strategy(query, strategy, context)
                        all_profiles.extend(profiles)

                        logger.info(f"{strategy.name} + '{query}': {len(profiles)} profils")
                        time.sleep(2)  # Pause anti-détection

                    except Exception as e:
                        logger.error(f"Erreur {strategy.name}: {e}")
                        continue

            return self._post_process_profiles(all_profiles, need, max_profiles)

        except Exception as e:
            logger.error(f"Erreur search_profiles_revolutionary: {e}")
            return []
        finally:
            self._safe_quit()

    def _execute_strategy(self, query, strategy, context):
        profiles = []

        try:
            search_url = strategy.url_pattern.format(query=quote_plus(query))
            self.driver.get(search_url)
            time.sleep(strategy.wait_time)

            # Scroll intelligent
            for _ in range(strategy.scroll_count):
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(2)

            # Extraction URLs
            profile_urls = ProfileExtractor.extract_profile_urls(self.driver, strategy.max_results)

            # Scraping individuel
            for url in profile_urls:
                try:
                    profile_data = ProfileExtractor.extract_profile_data(self.driver, url)
                    if profile_data:
                        profile_data['search_context'] = context
                        profile_data['strategy'] = strategy.name
                        profiles.append(profile_data)
                    time.sleep(1)
                except Exception as e:
                    logger.warning(f"Erreur profil {url}: {e}")
                    continue

            return profiles

        except Exception as e:
            logger.error(f"Erreur stratégie {strategy.name}: {e}")
            return []

    def _post_process_profiles(self, profiles, need, max_profiles):
        if not profiles:
            return []

        # Déduplication par URL
        unique_profiles = {}
        for profile in profiles:
            url = profile['url']
            if url not in unique_profiles or profile['quality_score'] > unique_profiles[url]['quality_score']:
                unique_profiles[url] = profile

        deduplicated = list(unique_profiles.values())

        # Filtrage par qualité
        quality_filtered = [p for p in deduplicated if p['quality_score'] >= 4]

        # Calcul relevance score
        for profile in quality_filtered:
            profile['relevance_score'] = self._calculate_relevance_score(profile, need)

        # Enrichissement LLM
        if self.llm:
            enhanced = self._enhance_with_llm(quality_filtered[:15], need)
        else:
            enhanced = quality_filtered

        # Tri final
        enhanced.sort(key=lambda p: p['relevance_score'] + p['quality_score'], reverse=True)

        return enhanced[:max_profiles]

    def _calculate_relevance_score(self, profile, need):
        score = 0

        query_terms = []
        if need.industry:
            query_terms.extend(AdvancedSearchEngine._get_industry_keywords(need.industry))
        if need.skills_needed:
            query_terms.extend(need.skills_needed)

        headline = profile['headline'].lower()
        about = profile['about'].lower()

        for term in query_terms:
            if term.lower() in headline:
                score += 2
            elif term.lower() in about:
                score += 1

        return score

    def _enhance_with_llm(self, profiles, need):
        enhanced = []

        for profile in profiles:
            try:
                if len(profile['about']) > 50:
                    llm_data = self._process_with_llm(profile, need)
                    if llm_data:
                        profile.update(llm_data)

                enhanced.append(profile)

            except Exception as e:
                logger.warning(f"Erreur LLM pour {profile['name']}: {e}")
                enhanced.append(profile)

        return enhanced

    def _process_with_llm(self, profile, need):
        try:
            content = f"Name: {profile['name']}\nHeadline: {profile['headline']}\nAbout: {profile['about'][:800]}"

            prompt = f"""Extract structured data from this LinkedIn profile.
Focus on relevance to: {need.description}
Industry: {need.industry}
Skills needed: {', '.join(need.skills_needed)}

Profile:
{content}

Return JSON with:
- "skills": array of relevant skills (max 8)
- "experience": array of roles/companies (max 5)
- "summary": brief relevance summary (max 150 chars)

JSON only:"""

            response = self._call_llm_safe(prompt)
            return self._parse_llm_response(response)

        except Exception as e:
            logger.error(f"Erreur LLM: {e}")
            return None

    def _call_llm_safe(self, prompt):
        if not self.llm:
            return "{}"

        try:
            system = SystemMessagePromptTemplate.from_template(
                "Return only valid JSON without markdown formatting."
            )
            human = HumanMessagePromptTemplate.from_template("{input}")
            chat = ChatPromptTemplate.from_messages([system, human])
            chain = chat | self.llm | StrOutputParser()

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(chain.invoke, {"input": prompt})
                return future.result(timeout=25)

        except FuturesTimeoutError:
            logger.warning("Timeout LLM")
            return "{}"
        except Exception as e:
            logger.error(f"Erreur LLM: {e}")
            return "{}"

    def _parse_llm_response(self, response):
        try:
            # Nettoyage
            cleaned = response.strip()
            cleaned = re.sub(r'```json\s*', '', cleaned)
            cleaned = re.sub(r'```\s*$', '', cleaned)

            # Extraction JSON
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned, re.DOTALL)
            if not json_match:
                return None

            json_str = json_match.group()
            json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
            json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

            parsed = json.loads(json_str)

            result = {}
            if 'skills' in parsed and isinstance(parsed['skills'], list):
                result['skills'] = [str(s)[:50] for s in parsed['skills'][:8] if s]

            if 'experience' in parsed and isinstance(parsed['experience'], list):
                result['experience'] = [str(e)[:100] for e in parsed['experience'][:5] if e]

            if 'summary' in parsed:
                result['summary'] = str(parsed['summary'])[:150]

            return result

        except Exception as e:
            logger.error(f"Erreur parse LLM: {e}")
            return None

    def _smart_login(self):
        max_retries = 3

        for attempt in range(max_retries):
            try:
                self.driver.get("https://www.linkedin.com/feed/")
                time.sleep(4)

                current_url = self.driver.current_url.lower()

                if any(path in current_url for path in ['/feed', '/in/', '/mynetwork']):
                    logger.info("✅ Connexion LinkedIn détectée")
                    return True

                if any(path in current_url for path in ['login', 'uas/login']):
                    logger.info("🔐 Connexion manuelle requise...")
                    return self._wait_for_manual_login()

            except Exception as e:
                logger.error(f"Erreur connexion: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue

        return False

    def _wait_for_manual_login(self, max_wait=120):
        check_interval = 5

        for elapsed in range(0, max_wait, check_interval):
            try:
                current_url = self.driver.current_url.lower()

                if any(path in current_url for path in ['/feed', '/in/', '/mynetwork']):
                    logger.info("✅ Connexion manuelle réussie!")
                    return True

                if elapsed % 20 == 0:
                    logger.info(f"⏳ Attente connexion... ({max_wait - elapsed}s)")

                time.sleep(check_interval)

            except:
                continue

        return False

    def _init_driver(self):
        for attempt in range(self.retry_count):
            try:
                chrome_manager.cleanup_all_chrome()
                time.sleep(1)

                opts = webdriver.ChromeOptions()

                # Options optimisées
                options = [
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--disable-web-security",
                    "--disable-blink-features=AutomationControlled",
                    "--disable-extensions",
                    "--disable-plugins",
                    "--disable-images",
                    "--disable-background-timer-throttling"
                ]

                for option in options:
                    opts.add_argument(option)

                # Gestion profil
                if self.force_new_session or getattr(settings, 'DEBUG', False):
                    if os.path.exists(self.user_data_dir):
                        import shutil
                        shutil.rmtree(self.user_data_dir, ignore_errors=True)
                        time.sleep(2)

                os.makedirs(self.user_data_dir, exist_ok=True)
                opts.add_argument(f"--user-data-dir={self.user_data_dir}")

                if not getattr(settings, 'DEBUG', False):
                    opts.add_argument("--headless=new")

                opts.add_experimental_option('useAutomationExtension', False)
                opts.add_experimental_option("excludeSwitches", ["enable-automation"])

                self.driver = webdriver.Chrome(options=opts)
                self.driver.set_page_load_timeout(60)
                self.driver.implicitly_wait(10)

                # Test
                self.driver.get("data:text/html,<html><body><h1>Test OK</h1></body></html>")

                # Track PID
                chrome_manager.track_process(self.driver.service.process.pid)

                logger.info(f"✅ Driver Chrome initialisé (tentative {attempt + 1})")
                return

            except Exception as e:
                logger.error(f"❌ Échec Chrome (tentative {attempt + 1}): {e}")
                if attempt < self.retry_count - 1:
                    time.sleep(3)
                else:
                    raise Exception(f"Impossible d'initialiser Chrome après {self.retry_count} tentatives")

    def _safe_quit(self):
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            finally:
                self.driver = None
                chrome_manager.cleanup_all_chrome()


# Classe de compatibilité avec votre code existant
class LinkedInScraper(AdvancedLinkedInScraper):
    """Classe de compatibilité avec l'ancien code"""

    def __init__(self, force_new_session=False, retry_count=3):
        super().__init__(force_new_session, retry_count)
        self.USER_DATA_DIR = self.user_data_dir

    def search_profiles(self, keywords: str, max_profiles=10):
        """Méthode de compatibilité"""
        need = type('Need', (), {
            'description': keywords,
            'industry': '',
            'skills_needed': keywords.split() if keywords else [],
            'need_type': 'OTHER'
        })()

        profiles_data = self.search_profiles_revolutionary(need, max_profiles)

        # Conversion en format attendu
        return [self._convert_profile_data(p) for p in profiles_data]

    def _convert_profile_data(self, profile_data):
        """Convertit vers le format attendu par votre code"""
        return {
            "url": profile_data.get("url", ""),
            "name": profile_data.get("name", ""),
            "headline": profile_data.get("headline", ""),
            "about": profile_data.get("about", ""),
            "avatar_url": profile_data.get("avatar_url", ""),
            "experience": profile_data.get("experience", []),
            "education": profile_data.get("education", []),
            "skills": profile_data.get("skills", []),
            "projects": profile_data.get("projects", []),
            "summary": profile_data.get("summary", ""),
            "quality_score": profile_data.get("quality_score", 0),
            "relevance_score": profile_data.get("relevance_score", 0)
        }

    def scrape_profile(self, url: str):
        """Scraping d'un profil individuel"""
        try:
            self._init_driver()
            if not self._smart_login():
                return None

            profile_data = ProfileExtractor.extract_profile_data(self.driver, url)
            return self._convert_profile_data(profile_data) if profile_data else None

        except Exception as e:
            logger.error(f"Erreur scraping {url}: {e}")
            return None
        finally:
            self._safe_quit()

    def init_driver(self):
        """Compatibilité"""
        self._init_driver()

    def _login(self):
        """Compatibilité"""
        return self._smart_login()


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def clean_json_field(field_data):
    """Convertit / valide un champ JSON du scraper."""
    if isinstance(field_data, str):
        try:
            return json.loads(field_data)
        except json.JSONDecodeError:
            return []
    return field_data or []


def format_match_reasons(reasons):
    """Formate les raisons de matching pour l'affichage HTML."""
    if not reasons:
        return ""

    if isinstance(reasons, str):
        try:
            reasons = json.loads(reasons)
        except json.JSONDecodeError:
            return reasons

    if isinstance(reasons, list):
        reasons_html = "<ul>"
        for reason in reasons:
            reasons_html += f"<li>{reason}</li>"
        reasons_html += "</ul>"
        return reasons_html

    return str(reasons)


def generate_alignment_chart(scores: dict) -> str:
    """Génère un graphique d'alignement"""
    try:
        fig, ax = plt.subplots(figsize=(9, 6))
        labels = list(scores.keys())
        values = list(scores.values())

        bars = ax.barh(labels, values, color="#A259FF", alpha=0.6)
        for bar, score in zip(bars, values):
            ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{score}%",
                va='center', fontsize=10
            )

        ax.set_xlim(0, 100)
        ax.set_xlabel("Alignement (%)")
        ax.set_title(f"Alignment Score – Vous & {labels[0].split()[0]}", fontsize=13, weight='bold')
        ax.invert_yaxis()
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        encoded = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close(fig)
        return f"data:image/png;base64,{encoded}"
    except Exception as e:
        logger.error(f"Erreur génération graphique: {e}")
        return ""


@require_GET
def proxy_image(request):
    """Proxy pour les images LinkedIn"""
    image_url = request.GET.get('url')
    if not image_url:
        return HttpResponse(status=400)

    if 'linkedin.com' not in image_url and 'licdn.com' not in image_url:
        return HttpResponse(status=403)

    try:
        response = requests.get(
            image_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10
        )
        if response.status_code == 200:
            return HttpResponse(response.content, content_type="image/jpeg")
        return HttpResponse(status=response.status_code)
    except Exception as e:
        logger.error(f"Erreur proxy image: {e}")
        return HttpResponse(status=500)


# =============================================================================
# VUES PRINCIPALES
# =============================================================================

def signup(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('express_need')
    else:
        form = UserCreationForm()
    return render(request, 'registration/signup.html', {'form': form})


@login_required
def express_need(request):
    if request.method == "POST":
        # Validation améliorée
        need_type = request.POST.get("need_type", "").strip()
        description = request.POST.get("description", "").strip()
        industry = request.POST.get("industry", "").strip()
        skills_input = request.POST.get("skills", "").strip()
        profile_url = request.POST.get("profile_url", "").strip()

        if not all([need_type, description, profile_url]):
            messages.error(request, "Veuillez remplir tous les champs obligatoires")
            return render(request, "profiles/express_need.html")

        skills = [s.strip() for s in skills_input.split(",") if s.strip()] if skills_input else []

        request.session['need'] = {
            "need_type": need_type,
            "description": description,
            "industry": industry,
            "skills": skills,
        }
        request.session['linkedin_url'] = profile_url
        return redirect("linkedin_login")

    return render(request, "profiles/express_need.html")


@login_required
def linkedin_login(request):
    return redirect("linkedin_callback")


@login_required
def linkedin_callback(request):
    if not request.session.get('linkedin_url'):
        messages.error(request, "URL LinkedIn manquante.")
        return redirect("express_need")

    url = request.session['linkedin_url']

    try:
        # Vérification conflit
        existing = LinkedInProfile.objects.filter(profile_url=url).exclude(user=request.user).first()
        if existing:
            messages.warning(request,
                             "Ce profil est déjà enregistré par un autre utilisateur. "
                             "Veuillez vous connecter à LinkedIn pour confirmer votre identité.")
            return redirect("linkedin_force_login")

        # Réutilisation ou création
        qs = LinkedInProfile.objects.filter(user=request.user, profile_url=url)
        if qs.exists():
            profile = qs.order_by("-id").first()
            created = False
        else:
            # Scraping avec nouveau scraper
            scraper = AdvancedLinkedInScraper(force_new_session=bool(existing))
            data = scraper.scrape_profile(url)

            if not data:
                raise Exception("Impossible de récupérer les données du profil LinkedIn")

            defaults = {
                "name": data.get("name", ""),
                "headline": data.get("headline", ""),
                "about": data.get("about", ""),
                "experience": clean_json_field(data.get("experience")),
                "education": clean_json_field(data.get("education")),
                "avatar_url": data.get("avatar_url", ""),
                "skills": clean_json_field(data.get("skills")),
                "projects": clean_json_field(data.get("projects")),
                "summary": data.get("summary", ""),
                "raw_data": data,
            }

            profile, created = LinkedInProfile.objects.update_or_create(
                user=request.user,
                profile_url=url,
                defaults=defaults
            )

        request.session['profile_id'] = str(profile.id)

        if created:
            messages.success(request, f"Profil LinkedIn importé: {profile.name}")
        else:
            messages.info(request, f"Profil LinkedIn mis à jour: {profile.name}")

        logger.info(f"LinkedInProfile {'créé' if created else 'réutilisé'} pour {request.user}")
        return redirect("do_matching")

    except Exception as e:
        logger.error(f"Erreur scraping LinkedIn: {str(e)}")
        messages.error(request, f"Erreur lors de la récupération du profil LinkedIn: {str(e)}")
        return redirect("express_need")


@login_required
def do_matching(request):
    """Matching révolutionnaire avec recherche LinkedIn avancée"""
    if not request.session.get('need') or not request.session.get('profile_id'):
        messages.warning(request, "Veuillez d'abord spécifier votre besoin et profil LinkedIn")
        return redirect("express_need")

    try:
        # Création du besoin
        need_data = request.session['need']
        need = UserNeed.objects.create(
            user=request.user,
            need_type=need_data["need_type"],
            description=need_data["description"],
            industry=need_data["industry"],
            skills_needed=need_data["skills"]
        )

        # Récupération profil utilisateur
        profile = get_object_or_404(LinkedInProfile, id=request.session['profile_id'], user=request.user)

        # 1. Candidats locaux
        local_candidates = list(LinkedInProfile.objects.exclude(id=profile.id))
        logger.info(f"Candidats locaux: {len(local_candidates)}")

        # 2. Recherche LinkedIn révolutionnaire
        live_profiles_objects = []
        search_stats = {
            'total_searched': 0,
            'new_profiles_found': 0,
            'strategies_used': 0,
            'search_time': 0
        }

        try:
            start_time = time.time()
            scraper = AdvancedLinkedInScraper()

            # *** RECHERCHE RÉVOLUTIONNAIRE ***
            live_profiles_data = scraper.search_profiles_revolutionary(need, max_profiles=25)

            search_stats['search_time'] = time.time() - start_time
            search_stats['total_searched'] = len(live_profiles_data)
            search_stats['strategies_used'] = len(AdvancedSearchEngine.get_search_strategies())

            logger.info(
                f"Recherche révolutionnaire: {len(live_profiles_data)} profils en {search_stats['search_time']:.1f}s")

            # Conversion en objets LinkedInProfile
            for profile_data in live_profiles_data:
                try:
                    if not profile_data.get('name') or len(profile_data.get('name', '')) < 2:
                        continue

                    # Vérification existence
                    existing_profile = LinkedInProfile.objects.filter(
                        profile_url=profile_data.get("url", "")
                    ).first()

                    if existing_profile:
                        # Mise à jour si données meilleures
                        if profile_data.get('quality_score', 0) > 5:
                            existing_profile.headline = profile_data.get("headline", existing_profile.headline)
                            existing_profile.about = profile_data.get("about", existing_profile.about)
                            existing_profile.skills = profile_data.get("skills", existing_profile.skills)
                            existing_profile.save()
                        live_profiles_objects.append(existing_profile)
                    else:
                        # Création nouveau profil
                        new_profile = LinkedInProfile.objects.create(
                            name=profile_data.get("name", "")[:200],
                            headline=profile_data.get("headline", "")[:300],
                            about=profile_data.get("about", ""),
                            profile_url=profile_data.get("url", ""),
                            avatar_url=profile_data.get("avatar_url", ""),
                            experience=profile_data.get("experience", []),
                            education=profile_data.get("education", []),
                            skills=profile_data.get("skills", []),
                            projects=profile_data.get("projects", []),
                            summary=profile_data.get("summary", ""),
                            raw_data={
                                **profile_data,
                                'search_metadata': {
                                    'extraction_timestamp': time.time(),
                                    'quality_score': profile_data.get('quality_score', 0),
                                    'relevance_score': profile_data.get('relevance_score', 0),
                                    'search_context': profile_data.get('search_context', ''),
                                    'strategy': profile_data.get('strategy', ''),
                                    'search_query_context': {
                                        'industry': need.industry,
                                        'need_type': need.need_type,
                                        'skills_needed': need.skills_needed
                                    }
                                }
                            },
                            user=None  # Profil externe
                        )
                        live_profiles_objects.append(new_profile)
                        search_stats['new_profiles_found'] += 1

                        logger.info(
                            f"Nouveau profil: {new_profile.name} (Q:{profile_data.get('quality_score', 0):.1f}, R:{profile_data.get('relevance_score', 0):.1f})")

                except Exception as e:
                    logger.warning(f"Erreur conversion profil {profile_data.get('url', 'Unknown')}: {e}")
                    continue

        except Exception as e:
            logger.error(f"Erreur recherche révolutionnaire: {e}")

        # 3. Fusion intelligente
        all_candidates = {}

        # Profils locaux
        for candidate in local_candidates:
            if candidate.profile_url:
                all_candidates[candidate.profile_url] = candidate

        # Profils live (priorité)
        for candidate in live_profiles_objects:
            if candidate.profile_url:
                all_candidates[candidate.profile_url] = candidate

        final_candidates = list(all_candidates.values())
        logger.info(f"Candidats finaux: {len(final_candidates)}")

        # 4. Matching LLM avancé
        raw_matches = matcher.find_matches(profile, need, final_candidates, top_n=8)
        logger.info(f"Matches LLM: {len(raw_matches)}")

        # 5. Sauvegarde avec enrichissement
        saved_matches = []
        for i, match_data in enumerate(raw_matches):
            try:
                candidate_profile = match_data["profile"]
                if not isinstance(candidate_profile, LinkedInProfile):
                    continue

                # Enrichissement des raisons
                reasons = match_data.get("reasons", [])
                enriched_reasons = []

                for reason in reasons:
                    reason_lower = reason.lower()
                    if 'skill' in reason_lower or 'compétence' in reason_lower:
                        enriched_reasons.append(f"🎯 {reason}")
                    elif 'experience' in reason_lower or 'expérience' in reason_lower:
                        enriched_reasons.append(f"💼 {reason}")
                    elif 'industry' in reason_lower or 'secteur' in reason_lower:
                        enriched_reasons.append(f"🏢 {reason}")
                    else:
                        enriched_reasons.append(f"✅ {reason}")

                # Score combiné avec métadonnées
                base_score = match_data.get("score", 0)
                raw_data = getattr(candidate_profile, 'raw_data', {})
                search_metadata = raw_data.get('search_metadata', {})

                quality_bonus = search_metadata.get('quality_score', 0) * 0.1
                relevance_bonus = search_metadata.get('relevance_score', 0) * 0.15
                combined_score = base_score + quality_bonus + relevance_bonus

                match = Match.objects.create(
                    seeker=request.user,
                    profile=candidate_profile,
                    score=min(combined_score, 10.0),
                    match_reasons=enriched_reasons,
                    fit_analysis=match_data.get("fit_analysis", ""),
                    status="PENDING"
                )
                saved_matches.append(match)

            except Exception as e:
                logger.error(f"Erreur création match: {e}")
                continue

        # 6. Tri final
        saved_matches.sort(key=lambda m: m.score, reverse=True)

        # 7. Contexte enrichi
        def enhanced_profile_to_dict(p):
            raw_data = getattr(p, 'raw_data', {}) or {}
            search_metadata = raw_data.get('search_metadata', {})

            return {
                "id": getattr(p, "id", None),
                "name": p.name,
                "headline": p.headline,
                "about": p.about[:300] + "..." if len(p.about) > 300 else p.about,
                "profile_url": p.profile_url,
                "avatar_url": getattr(p, 'avatar_url', ''),
                "skills": getattr(p, 'skills', [])[:8],
                "is_new": search_metadata.get('extraction_timestamp', 0) > time.time() - 7200,
                "quality_score": search_metadata.get('quality_score', 0),
                "relevance_score": search_metadata.get('relevance_score', 0),
                "search_strategy": search_metadata.get('strategy', ''),
                "search_context": search_metadata.get('search_context', '')
            }

        context = {
            "profile": enhanced_profile_to_dict(profile),
            "need": {
                "id": need.id,
                "need_type": need.need_type,
                "description": need.description,
                "industry": need.industry,
                "skills_needed": need.skills_needed
            },
            "matches": [{
                "id": m.id,
                "profile": enhanced_profile_to_dict(m.profile),
                "score": m.score,
                "match_reasons": m.match_reasons,
                "fit_analysis": m.fit_analysis,
                "status": m.status,
                "rank": i + 1
            } for i, m in enumerate(saved_matches)],
            "search_stats": {
                **search_stats,
                "local_profiles": len(local_candidates),
                "total_candidates": len(final_candidates),
                "matches_found": len(saved_matches),
                "avg_quality_score": sum(
                    getattr(m.profile, 'raw_data', {}).get('search_metadata', {}).get('quality_score', 0)
                    for m in saved_matches
                ) / len(saved_matches) if saved_matches else 0,
                "success_rate": (len(saved_matches) / max(search_stats['total_searched'], 1)) * 100
            },
            "advanced_features": {
                "multi_strategy_search": True,
                "ai_enhanced": True,
                "real_time_search": True,
                "quality_filtering": True
            },
            "debug_mode": getattr(settings, 'DEBUG', False),
            "need_choices": UserNeed._meta.get_field('need_type').choices
        }

        # Messages de résultat
        if saved_matches:
            success_msg = f"✅ {len(saved_matches)} correspondances trouvées"
            if search_stats['new_profiles_found'] > 0:
                success_msg += f" ({search_stats['new_profiles_found']} nouveaux profils)"
            messages.success(request, success_msg)
        else:
            messages.warning(request, "Aucune correspondance trouvée. Essayez d'élargir vos critères.")

        return render(request, "profiles/match_interface.html", context)

    except Exception as e:
        logger.error(f"Erreur do_matching: {str(e)}")
        messages.error(request, f"Erreur lors de la recherche: {str(e)}")
        return redirect("express_need")


@login_required
def update_need(request, pk):
    """Mise à jour d'un besoin"""
    try:
        need = get_object_or_404(UserNeed, id=pk, user=request.user)

        if request.method == "POST":
            need.need_type = request.POST.get("need_type", "")
            need.description = request.POST.get("description", "")
            need.industry = request.POST.get("industry", "")
            skills = request.POST.get("skills", "")
            need.skills_needed = [s.strip() for s in skills.split(",") if s.strip()]
            need.save()

            request.session['need'] = {
                "need_type": need.need_type,
                "description": need.description,
                "industry": need.industry,
                "skills": need.skills_needed
            }
            messages.success(request, "Besoin mis à jour avec succès.")
            return redirect("do_matching")

    except Exception as e:
        logger.error(f"Erreur update_need: {str(e)}")
        messages.error(request, "Erreur lors de la mise à jour du besoin")

    return redirect("do_matching")


@login_required
def linkedin_force_login(request):
    """Force une nouvelle connexion LinkedIn"""
    if not request.session.get('linkedin_url'):
        messages.error(request, "URL LinkedIn manquante.")
        return redirect("express_need")

    # Supprime le cache Chrome
    user_data_dir = os.path.join(settings.BASE_DIR, "linkedin_profile_advanced")
    if os.path.exists(user_data_dir):
        import shutil
        shutil.rmtree(user_data_dir, ignore_errors=True)

    return redirect("linkedin_callback")


@login_required
def match_detail(request, match_id):
    """Vue détaillée d'un match avec génération de scores d'alignement"""
    try:
        # Récupération du match
        match = get_object_or_404(Match, id=match_id, seeker=request.user)

        # Avatars
        seeker_profile = LinkedInProfile.objects.filter(user=request.user).first()
        seeker_avatar_url = ""
        if seeker_profile and seeker_profile.avatar_url:
            seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_profile.avatar_url)}"

        matched_avatar_url = ""
        if match.profile.avatar_url:
            matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(match.profile.avatar_url)}"

        # Génération scores d'alignement via LLM
        alignment_scores = generate_alignment_scores(match)
        bar_chart_url = generate_alignment_chart(alignment_scores)

        # Configuration des bulles
        bubble_groups = [
            {"id": "curve1", "group": "Prometteuse", "cls": "grey", "main": "Synergie globale", "subs": []},
            {"id": "curve2", "group": "Solide", "cls": "purple", "main": "Résilience", "subs": []},
            {
                "id": "curve3", "group": "Moyenne", "cls": "pink", "main": "",
                "subs": [
                    {"label": "Communication", "score_key": "Communication et style relationnel"},
                    {"label": "Résolution", "score_key": "Gestion des conflits"}
                ]
            },
            {"id": "curve4", "group": "À risque", "cls": "orange", "main": "Stabilité émotionnelle", "subs": []},
            {"id": "curve5", "group": "Très fort", "cls": "red", "main": "Vision & valeurs", "subs": []},
            {"id": "curve6", "group": "Excellente", "cls": "pink", "main": "Complémentarité", "subs": []},
            {"id": "curve7", "group": "Limite basse", "cls": "purple", "main": "Rythme & org.", "subs": []},
        ]

        # Calcul positions sous-bulles
        for grp in bubble_groups:
            n = len(grp["subs"])
            if n:
                centre, rayon, taille = 70, 70, 60
                for i, sub in enumerate(grp["subs"]):
                    angle = math.radians(i * 360 / n)
                    sub["left"] = centre + rayon * math.cos(angle) - taille / 2
                    sub["top"] = centre + rayon * math.sin(angle) - taille / 2

        return render(request, "profiles/match_detail.html", {
            "match": match,
            "user": request.user,
            "bar_chart_url": mark_safe(bar_chart_url),
            "bubble_groups": bubble_groups,
            "seeker_avatar_url": seeker_avatar_url,
            "matched_avatar_url": matched_avatar_url,
            "is_self_match": (match.profile.user_id == request.user.id) if match.profile.user_id else False,
        })

    except Exception as e:
        logger.error(f"Erreur match_detail: {e}")
        messages.error(request, "Erreur lors de l'affichage des détails")
        return redirect("do_matching")


def generate_alignment_scores(match):
    """Génère les scores d'alignement via LLM"""
    default_scores = {
        "Vision stratégique": 90,
        "Complémentarité des rôles": 85,
        "Communication et style relationnel": 60,
        "Rythme et organisation du travail": 55,
        "Stabilité émotionnelle": 40,
        "Gestion des conflits": 60,
        "Résilience et gestion du stress": 80,
        "Alignement des valeurs": 75,
        "Synergie potentielle": 70
    }

    # Vérification cache
    if hasattr(match, 'alignment_scores') and match.alignment_scores:
        return match.alignment_scores

    # Préparation prompt
    reasons_text = ""
    if isinstance(match.match_reasons, (list, tuple)):
        reasons_text = "\n".join(f"- {r}" for r in match.match_reasons)
    else:
        reasons_text = str(match.match_reasons)

    prompt = f"""
Tu es un expert en évaluation de synergie. Voici :
- Score global de matching : {match.score:.0f}%
- Raisons du matching :
{reasons_text}

Répartis ce score sur ces domaines en JSON :
Vision stratégique,
Complémentarité des rôles,
Communication et style relationnel,
Rythme et organisation du travail,
Stabilité émotionnelle,
Gestion des conflits,
Résilience et gestion du stress,
Alignement des valeurs,
Synergie potentielle.

Retourne SEULEMENT un JSON avec ces clés et des valeurs entières 0-100.
""".strip()

    try:
        llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
        system = SystemMessagePromptTemplate.from_template(
            "Tu ne renvoies qu'un JSON de scores d'alignement."
        )
        human = HumanMessagePromptTemplate.from_template("{input}")
        chat = ChatPromptTemplate.from_messages([system, human])
        chain = chat | llm | StrOutputParser()

        raw = chain.invoke({"input": prompt})
        blocs = re.findall(r'(\{[\s\S]*?\})', raw)

        if not blocs:
            raise ValueError(f"Aucun JSON extrait: {raw}")

        payload = blocs[-1]
        raw_scores = json.loads(payload)

        alignment_scores = {}
        for domain in default_scores:
            val = raw_scores.get(domain, default_scores[domain])
            try:
                num = int(re.search(r'\d+', str(val)).group())
                alignment_scores[domain] = max(0, min(100, num))
            except:
                alignment_scores[domain] = default_scores[domain]

        return alignment_scores

    except Exception as e:
        logger.error(f"Erreur génération scores alignement: {e}")
        return default_scores





# import base64
# import io
# import os
# import json
# import logging
# import re
# import time
# from typing import Dict, Any
# from urllib.parse import quote_plus
#
# from bson import ObjectId
# from bson.errors import InvalidId
# from django.conf import settings
# from django.contrib import messages
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, redirect, get_object_or_404
# from django.core.exceptions import ValidationError
# from bs4 import BeautifulSoup
# from matplotlib import pyplot as plt
# from selenium import webdriver
# from selenium.webdriver.common.by import By
# from selenium.webdriver.support.ui import WebDriverWait
# from selenium.webdriver.support import expected_conditions as EC
# from selenium.common.exceptions import (
#     WebDriverException, TimeoutException,
#     SessionNotCreatedException, NoSuchElementException
# )
#
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import (
#     SystemMessagePromptTemplate,
#     HumanMessagePromptTemplate,
#     ChatPromptTemplate
# )
# from langchain_core.output_parsers import StrOutputParser
#
# from .models import LinkedInProfile, UserNeed, Match
# from .matching import ProfileMatcher
#
# logger = logging.getLogger(__name__)
# matcher = ProfileMatcher()
#
#
# def clean_json_field(field_data):
#     """Convertit / valide un champ JSON du scraper."""
#     if isinstance(field_data, str):
#         try:
#             return json.loads(field_data)
#         except json.JSONDecodeError:
#             return []
#     return field_data or []
#
#
# def format_match_reasons(reasons):
#     """Formate les raisons de matching pour l'affichage HTML."""
#     if not reasons:
#         return ""
#
#     if isinstance(reasons, str):
#         try:
#             reasons = json.loads(reasons)
#         except json.JSONDecodeError:
#             return reasons
#
#     if isinstance(reasons, list):
#         reasons_html = "<ul>"
#         for reason in reasons:
#             reasons_html += f"<li>{reason}</li>"
#         reasons_html += "</ul>"
#         return reasons_html
#
#     return str(reasons)
#
#
# from django.contrib.auth.forms import UserCreationForm
# from django.contrib.auth import login
#
#
# def signup(request):
#     if request.method == 'POST':
#         form = UserCreationForm(request.POST)
#         if form.is_valid():
#             user = form.save()
#             login(request, user)  # Connexion automatique après inscription
#             return redirect('express_need')
#     else:
#         form = UserCreationForm()
#     return render(request, 'registration/signup.html', {'form': form})
#
#
# @login_required
# def express_need(request):
#     if request.method == "POST":
#         request.session['need'] = {
#             "need_type": request.POST["need_type"],
#             "description": request.POST["description"],
#             "industry": request.POST.get("industry", ""),
#             "skills": [s.strip() for s in request.POST.get("skills", "").split(",") if s.strip()],
#         }
#         request.session['linkedin_url'] = request.POST["profile_url"].strip()
#         return redirect("linkedin_login")
#     return render(request, "profiles/express_need.html")
#
#
# @login_required
# def linkedin_login(request):
#     return redirect("linkedin_callback")
#
#
# @login_required
# def linkedin_callback(request):
#     if not request.session.get('linkedin_url'):
#         messages.error(request, "URL LinkedIn manquante.")
#         return redirect("express_need")
#
#     url = request.session['linkedin_url']
#
#     try:
#         # Vérifie si le profil existe déjà pour un autre utilisateur
#         existing = LinkedInProfile.objects.filter(profile_url=url).exclude(user=request.user).first()
#         if existing:
#             messages.warning(request,
#                              "Ce profil a déjà été enregistré par un autre utilisateur. "
#                              "Veuillez vous connecter à LinkedIn pour confirmer votre identité.")
#             return redirect("linkedin_force_login")
#
#         # Si le profil appartient déjà à cet utilisateur, on le réutilise
#         qs = LinkedInProfile.objects.filter(user=request.user, profile_url=url)
#         if qs.exists():
#             profile = qs.order_by("-id").first()
#             created = False
#         else:
#             # Scraping avec option pour forcer une nouvelle session si nécessaire
#             force_new = existing is not None  # Force une nouvelle session si le profil existe pour un autre user
#             scraper = LinkedInScraper(force_new_session=force_new)
#             data = scraper.scrape_profile(url)
#
#             defaults = {
#                 "name": data.get("name", ""),
#                 "headline": data.get("headline", ""),
#                 "about": data.get("about", ""),
#                 "experience": clean_json_field(data.get("experience")),
#                 "education": clean_json_field(data.get("education")),
#                 "avatar_url": data.get("avatar_url", ""),
#                 "skills": clean_json_field(data.get("skills")),
#                 "projects": clean_json_field(data.get("projects")),
#                 "summary": data.get("summary", ""),
#                 "raw_data": data,
#             }
#
#             profile, created = LinkedInProfile.objects.update_or_create(
#                 user=request.user,
#                 profile_url=url,
#                 defaults=defaults
#             )
#
#         request.session['profile_id'] = str(profile.id)
#         logger.info(f"LinkedInProfile {'créé' if created else 'réutilisé'} pour {request.user}")
#         return redirect("do_matching")
#
#     except Exception as e:
#         logger.error(f"Erreur lors du scraping LinkedIn: {str(e)}")
#         messages.error(request, f"Erreur lors de la récupération du profil LinkedIn: {str(e)}")
#         return redirect("express_need")
#
#
# @login_required
# def do_matching(request):
#     if not request.session.get('need') or not request.session.get('profile_id'):
#         messages.warning(request, "Veuillez d'abord spécifier votre besoin et profil LinkedIn")
#         return redirect("express_need")
#
#     try:
#         # Récupération du besoin exprimé
#         need_data = request.session['need']
#         need = UserNeed.objects.create(
#             user=request.user,
#             need_type=need_data["need_type"],
#             description=need_data["description"],
#             industry=need_data["industry"],
#             skills_needed=need_data["skills"]
#         )
#
#         # Récupération du profil utilisateur (seeker)
#         profile = get_object_or_404(LinkedInProfile, id=request.session['profile_id'], user=request.user)
#
#         # 1. Profils candidats dans la base locale
#         candidates = list(LinkedInProfile.objects.exclude(id=profile.id))
#
#         # 2. Recherche live LinkedIn via scraping (avec gestion d'erreur améliorée)
#         live_candidates = []
#         live_profiles_as_linkedin_objects = []
#
#         try:
#             scraper = LinkedInScraper()
#             keywords = f"{need.description} {' '.join(need.skills_needed)}"
#             live_profiles_data = scraper.search_profiles(keywords=keywords, max_profiles=5)
#
#             # Conversion des profils scrapés en objets LinkedInProfile temporaires
#             for data in live_profiles_data:
#                 try:
#                     # Vérifie si le profil existe déjà en base
#                     existing_profile = LinkedInProfile.objects.filter(
#                         profile_url=data.get("url", "")
#                     ).first()
#
#                     if existing_profile:
#                         live_profiles_as_linkedin_objects.append(existing_profile)
#                     else:
#                         # Crée un objet LinkedInProfile temporaire (non sauvé en base)
#                         temp_profile = LinkedInProfile(
#                             name=data.get("name", ""),
#                             headline=data.get("headline", ""),
#                             about=data.get("about", ""),
#                             profile_url=data.get("url", ""),
#                             avatar_url=data.get("avatar_url", ""),
#                             experience=data.get("experience", []),
#                             education=data.get("education", []),
#                             skills=data.get("skills", []),
#                             projects=data.get("projects", []),
#                             summary=data.get("summary", ""),
#                             raw_data=data,
#                             user=None  # Profil externe, pas d'utilisateur associé
#                         )
#                         # Sauvegarde en base pour pouvoir l'assigner au Match
#                         temp_profile.save()
#                         live_profiles_as_linkedin_objects.append(temp_profile)
#
#                 except Exception as e:
#                     logger.warning(f"Erreur lors de la conversion du profil: {e}")
#                     continue
#
#             logger.info(f"Profils scrapés live LinkedIn : {len(live_profiles_as_linkedin_objects)} profils trouvés")
#
#         except Exception as scraping_error:
#             logger.warning(f"Erreur lors du scraping live LinkedIn: {scraping_error}")
#             # On continue avec seulement les profils de la base locale
#
#         # 3. Fusion et déduplication des profils par URL
#         all_candidates_dict = {c.profile_url: c for c in candidates if c.profile_url}
#         for c in live_profiles_as_linkedin_objects:
#             if c.profile_url and c.profile_url not in all_candidates_dict:
#                 all_candidates_dict[c.profile_url] = c
#         all_candidates = list(all_candidates_dict.values())
#         logger.info(f"Total candidats après fusion: {len(all_candidates)}")
#
#         # 4. Matching via LLM
#         raw_matches = matcher.find_matches(profile, need, all_candidates, top_n=5)
#         logger.info(f"Nombre de correspondances trouvées: {len(raw_matches)}")
#
#         # 5. Sauvegarde des résultats en base
#         saved_matches = []
#         for match_data in raw_matches:
#             try:
#                 # Vérification que le profil est bien un LinkedInProfile
#                 candidate_profile = match_data["profile"]
#                 if not isinstance(candidate_profile, LinkedInProfile):
#                     logger.error(f"Le profil n'est pas un LinkedInProfile: {type(candidate_profile)}")
#                     continue
#
#                 match = Match.objects.create(
#                     seeker=request.user,
#                     profile=candidate_profile,
#                     score=match_data.get("score", 0),
#                     match_reasons=match_data.get("reasons", []),
#                     fit_analysis=match_data.get("fit_analysis", ""),
#                     status="PENDING"
#                 )
#                 saved_matches.append(match)
#             except Exception as e:
#                 logger.error(f"Erreur lors de la création du match: {str(e)}")
#                 continue
#
#         # 6. Préparation du contexte pour affichage
#         def profile_to_dict(p):
#             return {
#                 "id": getattr(p, "id", None),
#                 "name": p.name,
#                 "headline": p.headline,
#                 "about": p.about,
#                 "profile_url": p.profile_url
#             }
#
#         context = {
#             "profile": profile_to_dict(profile),
#             "need": {
#                 "id": need.id,
#                 "need_type": need.need_type,
#                 "description": need.description,
#                 "industry": need.industry,
#                 "skills_needed": need.skills_needed
#             },
#             "matches": [{
#                 "id": m.id,
#                 "profile": profile_to_dict(m.profile),
#                 "score": m.score,
#                 "match_reasons": m.match_reasons,
#                 "fit_analysis": m.fit_analysis,
#                 "status": m.status
#             } for m in saved_matches],
#             "debug_mode": settings.DEBUG if hasattr(settings, 'DEBUG') else False,
#             "raw_matches": raw_matches if (hasattr(settings, 'DEBUG') and settings.DEBUG) else None,
#             "need_choices": UserNeed._meta.get_field('need_type').choices
#         }
#
#         return render(request, "profiles/match_interface.html", context)
#
#     except Exception as e:
#         logger.error(f"Erreur dans do_matching: {str(e)}")
#         messages.error(request, f"Une erreur est survenue lors de la recherche de correspondances: {str(e)}")
#         return redirect("express_need")
#
#
# @login_required
# def update_need(request, pk):
#     try:
#         need = get_object_or_404(UserNeed, id=pk, user=request.user)
#
#         if request.method == "POST":
#             need.need_type = request.POST.get("need_type", "")
#             need.description = request.POST.get("description", "")
#             need.industry = request.POST.get("industry", "")
#             skills = request.POST.get("skills", "")
#             need.skills_needed = [s.strip() for s in skills.split(",") if s.strip()]
#             need.save()
#
#             request.session['need'] = {
#                 "need_type": need.need_type,
#                 "description": need.description,
#                 "industry": need.industry,
#                 "skills": need.skills_needed
#             }
#             messages.success(request, "Besoin mis à jour avec succès.")
#             return redirect("do_matching")
#
#     except Exception as e:
#         logger.error(f"Erreur dans update_need: {str(e)}")
#         messages.error(request, "Erreur lors de la mise à jour du besoin")
#
#     return redirect("do_matching")
#
#
# @login_required
# def linkedin_force_login(request):
#     """Vue pour forcer une nouvelle connexion LinkedIn"""
#     if not request.session.get('linkedin_url'):
#         messages.error(request, "URL LinkedIn manquante.")
#         return redirect("express_need")
#
#     # Supprime le dossier de session Chrome existant
#     user_data_dir = os.path.join(settings.BASE_DIR, "linkedin_profile", "Default")
#     if os.path.exists(user_data_dir):
#         import shutil
#         shutil.rmtree(user_data_dir, ignore_errors=True)
#
#     return redirect("linkedin_callback")
#
#
# class LinkedInScraper:
#     """Scrape LinkedIn via session persistante + consolidation LLM."""
#
#     USER_DATA_DIR = os.path.join(settings.BASE_DIR, "linkedin_profile")
#
#     def __init__(self, force_new_session=False, retry_count=3):
#         self.llm = None
#         self.driver = None
#         self.force_new_session = force_new_session
#         self.retry_count = retry_count
#
#         # Initialise le LLM avec gestion d'erreur
#         try:
#             self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#         except Exception as e:
#             logger.warning(f"Impossible d'initialiser le LLM: {e}")
#
#     def init_driver(self):
#         """Initialise le driver Chrome avec gestion d'erreur robuste"""
#         for attempt in range(self.retry_count):
#             try:
#                 # Nettoyage préventif des processus Chrome zombies
#                 self._cleanup_chrome_processes()
#
#                 opts = webdriver.ChromeOptions()
#
#                 # Options de base pour la stabilité
#                 opts.add_argument("--no-sandbox")
#                 opts.add_argument("--disable-dev-shm-usage")
#                 opts.add_argument("--disable-gpu")
#                 opts.add_argument("--disable-web-security")
#                 opts.add_argument("--disable-features=VizDisplayCompositor")
#                 opts.add_argument("--disable-blink-features=AutomationControlled")
#                 opts.add_argument("--disable-webrtc")
#                 opts.add_argument("--disable-extensions")
#                 opts.add_argument("--disable-plugins")
#                 opts.add_argument("--disable-images")  # Charge plus rapidement
#                 opts.add_argument("--enable-unsafe-swiftshader")  # Fix pour l'erreur SwiftShader
#                 opts.add_argument("--disable-software-rasterizer")
#                 opts.add_argument("--disable-background-timer-throttling")
#                 opts.add_argument("--disable-backgrounding-occluded-windows")
#                 opts.add_argument("--disable-renderer-backgrounding")
#
#                 # Gestion des profils utilisateur
#                 if self.force_new_session or settings.DEBUG:
#                     if os.path.exists(self.USER_DATA_DIR):
#                         import shutil
#                         shutil.rmtree(self.USER_DATA_DIR, ignore_errors=True)
#                         time.sleep(1)  # Attendre que le nettoyage soit effectif
#
#                 os.makedirs(self.USER_DATA_DIR, exist_ok=True)
#                 opts.add_argument(f"--user-data-dir={self.USER_DATA_DIR}")
#
#                 # Mode headless en production
#                 if not settings.DEBUG:
#                     opts.add_argument("--headless=new")  # Nouvelle syntaxe headless
#
#                 # Timeouts et limites
#                 opts.add_argument("--page-load-strategy=eager")
#                 opts.add_experimental_option('useAutomationExtension', False)
#                 opts.add_experimental_option("excludeSwitches", ["enable-automation"])
#
#                 # Création du driver
#                 self.driver = webdriver.Chrome(options=opts)
#                 self.driver.set_page_load_timeout(30)
#                 self.driver.implicitly_wait(10)
#
#                 # Test de fonctionnement
#                 self.driver.get("https://www.google.com")
#                 logger.info("Driver Chrome initialisé avec succès")
#                 return
#
#             except SessionNotCreatedException as e:
#                 logger.error(f"Tentative {attempt + 1}: Erreur de création de session Chrome: {e}")
#                 if attempt == self.retry_count - 1:
#                     raise Exception("Impossible de créer une session Chrome après plusieurs tentatives")
#                 time.sleep(2)
#
#             except Exception as e:
#                 logger.error(f"Tentative {attempt + 1}: Erreur d'initialisation du driver: {e}")
#                 if attempt == self.retry_count - 1:
#                     raise Exception(f"Impossible d'initialiser Chrome: {e}")
#                 time.sleep(2)
#
#     def _cleanup_chrome_processes(self):
#         """Nettoie les processus Chrome zombies"""
#         try:
#             import psutil
#             for proc in psutil.process_iter(['pid', 'name']):
#                 if 'chrome' in proc.info['name'].lower():
#                     try:
#                         proc.kill()
#                     except:
#                         pass
#         except ImportError:
#             # psutil n'est pas installé, on passe
#             pass
#         except Exception as e:
#             logger.warning(f"Erreur lors du nettoyage des processus Chrome: {e}")
#
#     def search_profiles(self, keywords: str, max_profiles=10) -> list[dict]:
#         """Recherche de profils avec gestion d'erreur robuste"""
#         profiles = []
#
#         try:
#             self.init_driver()
#
#             # Tentative de connexion avec retry
#             login_success = False
#             for attempt in range(3):
#                 try:
#                     self._login()
#                     login_success = True
#                     break
#                 except Exception as e:
#                     logger.warning(f"Tentative de connexion {attempt + 1} échouée: {e}")
#                     if attempt < 2:
#                         time.sleep(5)
#
#             if not login_success:
#                 logger.error("Impossible de se connecter à LinkedIn")
#                 return profiles
#
#             # Recherche des profils
#             search_url = f"https://www.linkedin.com/search/results/people/?keywords={quote_plus(keywords)}"
#             self.driver.get(search_url)
#             time.sleep(5)
#
#             # Scroll pour charger plus de contenu
#             self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
#             time.sleep(3)
#
#             # Collecte des liens de profils avec gestion des stale elements
#             try:
#                 # Re-trouve les éléments à chaque fois pour éviter les stale references
#                 profile_links_elements = self.driver.find_elements(By.XPATH, "//a[contains(@href, '/in/')]")
#                 profile_urls = []
#
#                 # Extrait d'abord toutes les URLs pour éviter les stale elements
#                 for link in profile_links_elements:
#                     try:
#                         url = link.get_attribute("href")
#                         if url and '/in/' in url:
#                             profile_urls.append(url)
#                     except Exception:
#                         continue  # Ignore les éléments stale
#
#                 logger.info(f"Nombre de liens de profils trouvés : {len(profile_urls)}")
#
#                 seen_urls = set()
#                 for url in profile_urls:
#                     if len(profiles) >= max_profiles:
#                         break
#
#                     if url not in seen_urls:
#                         seen_urls.add(url)
#                         try:
#                             profile_data = self.scrape_profile(url)
#                             if profile_data:
#                                 profiles.append(profile_data)
#                         except Exception as e:
#                             logger.warning(f"Erreur scraping profil {url}: {e}")
#                             continue
#
#             except Exception as e:
#                 logger.error(f"Erreur lors de la collecte des liens: {e}")
#
#         except Exception as e:
#             logger.error(f"Erreur lors de la recherche de profils: {e}")
#         finally:
#             self._safe_quit()
#
#         return profiles
#
#     def _login(self):
#         """Connexion LinkedIn avec gestion d'erreur améliorée"""
#         try:
#             self.driver.get("https://www.linkedin.com/feed/")
#             time.sleep(3)
#
#             # Vérification si déjà connecté
#             if "/feed" in self.driver.current_url:
#                 logger.info("✅ Déjà connecté à LinkedIn")
#                 return
#
#             logger.info("🔐 Connexion manuelle requise...")
#             self.driver.get("https://www.linkedin.com/login")
#
#             # Attente de la connexion manuelle
#             try:
#                 WebDriverWait(self.driver, 120).until(
#                     lambda d: "/feed" in d.current_url or "checkpoint" in d.current_url
#                 )
#                 logger.info("✅ Connexion manuelle réussie")
#             except TimeoutException:
#                 raise Exception("⛔ Temps écoulé : connexion LinkedIn non effectuée")
#
#         except Exception as e:
#             logger.error(f"Erreur lors de la connexion LinkedIn: {e}")
#             raise
#
#     def scrape_profile(self, url: str) -> Dict[str, Any]:
#         """Scraping d'un profil avec gestion d'erreur robuste"""
#         try:
#             # Réinitialise le driver si nécessaire
#             if not self.driver:
#                 self.init_driver()
#                 self._login()
#
#             self.driver.get(url)
#
#             # Attente du chargement avec timeout
#             try:
#                 WebDriverWait(self.driver, 30).until(
#                     EC.presence_of_element_located((By.TAG_NAME, "main"))
#                 )
#             except TimeoutException:
#                 logger.warning(f"Timeout lors du chargement de {url}")
#                 return None
#
#             time.sleep(2)
#
#             soup = BeautifulSoup(self.driver.page_source, "html.parser")
#             main = soup.find("main")
#
#             if not main:
#                 logger.warning(f"Aucun contenu principal trouvé pour {url}")
#                 return None
#
#             # Extraction des données de base
#             profile_data = {
#                 "url": url,
#                 "name": "",
#                 "headline": "",
#                 "location": "",
#                 "about": "",
#                 "avatar_url": ""
#             }
#
#             # Récupération sécurisée des éléments
#             try:
#                 # Nom
#                 name_el = main.find("h1")
#                 if name_el:
#                     profile_data["name"] = name_el.get_text(strip=True)
#
#                 # Titre professionnel
#                 head_el = main.select_one("div.text-body-medium.break-words")
#                 if head_el:
#                     profile_data["headline"] = head_el.get_text(strip=True)
#
#                 # Localisation
#                 loc_el = main.select_one("span.text-body-small.t-black--light")
#                 if loc_el:
#                     profile_data["location"] = loc_el.get_text(strip=True)
#
#                 # Section À propos
#                 about_sec = soup.find("section", {"id": "about"})
#                 if about_sec:
#                     profile_data["about"] = about_sec.get_text(separator="\n", strip=True)
#
#                 # Photo de profil
#                 avatar_tag = (
#                         soup.select_one("img.pv-top-card-profile-picture__image") or
#                         soup.select_one("img.profile-photo-edit__preview") or
#                         soup.select_one("img.evi-image") or
#                         soup.find("img", {"class": lambda c: c and "profile" in c.lower()})
#                 )
#
#                 if avatar_tag:
#                     avatar_src = avatar_tag.get("src") or avatar_tag.get("data-delayed-url")
#                     if avatar_src and avatar_src.startswith("https"):
#                         profile_data["avatar_url"] = avatar_src
#
#             except Exception as e:
#                 logger.warning(f"Erreur lors de l'extraction des données de base: {e}")
#
#             # Traitement par LLM si disponible
#             if self.llm:
#                 try:
#                     # Déplier les sections "Voir plus"
#                     for xpath in ("//button[contains(text(),'See more')]", "//button[contains(text(),'Voir plus')]"):
#                         for btn in self.driver.find_elements(By.XPATH, xpath):
#                             try:
#                                 btn.click()
#                                 time.sleep(0.2)
#                             except:
#                                 pass
#
#                     # Extraction des sections pour le LLM
#                     blocks = main.find_all(
#                         lambda t: t.name in ("section", "div") and
#                                   any(c in t.get("class", []) for c in ("artdeco-card", "pv-profile-section"))
#                     ) or main.find_all(["section", "div"], recursive=False)
#
#                     sections = []
#                     for blk in blocks:
#                         txt = re.sub(r"\n+", "\n", blk.get_text(separator="\n", strip=True)).strip()
#                         if len(txt) > 50:
#                             sections.append(txt)
#
#                     if sections:
#                         details = self._process_llm(sections)
#                         profile_data.update(details)
#
#                 except Exception as e:
#                     logger.warning(f"Erreur lors du traitement LLM: {e}")
#
#             return profile_data
#
#         except Exception as e:
#             logger.error(f"Erreur lors du scraping de {url}: {e}")
#             return None
#
#     def _process_llm(self, sections):
#         """Traitement par LLM avec gestion d'erreur robuste"""
#         if not self.llm:
#             return {}
#
#         schema = {
#             "experience": [], "education": [],
#             "skills": [], "projects": [], "summary": ""
#         }
#
#         try:
#             # Traitement simplifié pour éviter les erreurs JSON
#             combined_text = "\n".join(sections[:3])  # Limite à 3 sections pour éviter la surcharge
#
#             prompt = f"""
# Extract information from this LinkedIn profile and return a valid JSON object with these exact keys:
# - "experience": array of job titles and companies
# - "education": array of schools and degrees
# - "skills": array of skill names
# - "projects": array of project names
# - "summary": string summary
#
# Profile content:
# {combined_text[:2000]}
#
# Return only valid JSON:
# """
#
#             raw_response = self._ask(prompt)
#
#             # Nettoyage de la réponse pour extraire le JSON
#             json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
#             if json_match:
#                 json_str = json_match.group()
#                 # Nettoyage des caractères problématiques
#                 json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
#                 json_str = re.sub(r',\s*}', '}', json_str)  # Supprime les virgules avant }
#                 json_str = re.sub(r',\s*]', ']', json_str)  # Supprime les virgules avant ]
#
#                 parsed_data = json.loads(json_str)
#
#                 # Validation et nettoyage des données
#                 result = {}
#                 for key in schema:
#                     if key in parsed_data:
#                         if key in ['experience', 'education', 'skills', 'projects']:
#                             result[key] = parsed_data[key] if isinstance(parsed_data[key], list) else []
#                         else:
#                             result[key] = str(parsed_data[key]) if parsed_data[key] else ""
#                     else:
#                         result[key] = schema[key]
#
#                 return result
#             else:
#                 logger.warning("Aucun JSON valide trouvé dans la réponse LLM")
#                 return schema
#
#         except json.JSONDecodeError as e:
#             logger.error(f"Erreur de parsing JSON: {e}")
#             return schema
#         except Exception as e:
#             logger.error(f"Erreur lors du traitement LLM: {e}")
#             return schema
#
#     def _ask(self, prompt: str) -> str:
#         """Appel LLM avec gestion d'erreur"""
#         try:
#             system = SystemMessagePromptTemplate.from_template(
#                 "You are a professional LinkedIn profile data extractor."
#             )
#             human = HumanMessagePromptTemplate.from_template("{input}")
#             chat = ChatPromptTemplate.from_messages([system, human])
#             chain = chat | self.llm | StrOutputParser()
#             return chain.invoke({"input": prompt})
#         except Exception as e:
#             logger.error(f"Erreur lors de l'appel LLM: {e}")
#             return "{}"
#
#     def _safe_quit(self):
#         """Fermeture sécurisée du driver"""
#         if self.driver:
#             try:
#                 self.driver.quit()
#             except Exception as e:
#                 logger.warning(f"Erreur lors de la fermeture du driver: {e}")
#             finally:
#                 self.driver = None
#
#     def __del__(self):
#         """Destructeur pour s'assurer que le driver est fermé"""
#         self._safe_quit()
#
#
# # Matplotlib configuration
# import matplotlib
#
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import io
# import base64
# import math
#
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
# from .models import Match
#
#
# def generate_alignment_chart(scores: dict) -> str:
#     """Génère un graphique d'alignement avec gestion d'erreur"""
#     try:
#         fig, ax = plt.subplots(figsize=(9, 6))
#         labels = list(scores.keys())
#         values = list(scores.values())
#
#         bars = ax.barh(labels, values, color="#A259FF", alpha=0.6)
#         for bar, score in zip(bars, values):
#             ax.text(
#                 bar.get_width() + 1,
#                 bar.get_y() + bar.get_height() / 2,
#                 f"{score}%",
#                 va='center', fontsize=10
#             )
#
#         ax.set_xlim(0, 100)
#         ax.set_xlabel("Alignement (%)")
#         ax.set_title(f"Alignment Score – Vous & {labels[0].split()[0]}", fontsize=13, weight='bold')
#         ax.invert_yaxis()
#         plt.tight_layout()
#
#         buffer = io.BytesIO()
#         plt.savefig(buffer, format='png')
#         buffer.seek(0)
#         encoded = base64.b64encode(buffer.read()).decode('utf-8')
#         plt.close(fig)
#         return f"data:image/png;base64,{encoded}"
#     except Exception as e:
#         logger.error(f"Erreur lors de la génération du graphique: {e}")
#         return ""
#
#
# import requests
# from django.http import HttpResponse
# from django.views.decorators.http import require_GET
# from django.urls import reverse
# from urllib.parse import quote_plus
#
#
# @require_GET
# def proxy_image(request):
#     """Proxy pour les images avec gestion d'erreur"""
#     image_url = request.GET.get('url')
#     if not image_url:
#         return HttpResponse(status=400)
#
#     try:
#         response = requests.get(
#             image_url,
#             headers={"User-Agent": "Mozilla/5.0"},
#             timeout=10
#         )
#         if response.status_code == 200:
#             return HttpResponse(response.content, content_type="image/jpeg")
#         return HttpResponse(status=response.status_code)
#     except Exception as e:
#         logger.error(f"Erreur lors du proxy d'image: {e}")
#         return HttpResponse(status=500)
#
#
# @login_required
# def match_detail(request, match_id):
#     """Vue détaillée du match avec gestion d'erreur robuste"""
#     try:
#         # 1) Récupération du match pour l'utilisateur connecté (seeker)
#         match = get_object_or_404(Match, id=match_id, seeker=request.user)
#
#         # 2) Récupération du LinkedInProfile du seeker (utilisateur connecté)
#         seeker_profile = LinkedInProfile.objects.filter(user=request.user).order_by('id').first()
#         if seeker_profile:
#             logger.info("✅ Seeker profile found")
#         else:
#             seeker_profile = None
#             logger.warning("⚠️ No seeker profile found")
#
#         # 3) Construction URL avatar seeker
#         seeker_avatar_url = ""
#         if seeker_profile and seeker_profile.avatar_url:
#             seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_profile.avatar_url)}"
#             logger.info("✅ Seeker avatar URL configured")
#
#         # 4) Construction URL avatar matched profile
#         matched_avatar_url = ""
#         if match.profile.avatar_url:
#             matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(match.profile.avatar_url)}"
#             logger.info("✅ Matched avatar URL configured")
#
#         # 5) Génération des scores d'alignement via LLM
#         alignment_scores = generate_alignment_scores(match)
#
#         # 6) Génération du graphique d'alignement
#         bar_chart_url = generate_alignment_chart(alignment_scores)
#
#         # 7) Préparation des bulles (configuration des groupes)
#         bubble_groups = [
#             {"id": "curve1", "group": "Prometteuse", "cls": "grey", "main": "Synergie globale", "subs": []},
#             {"id": "curve2", "group": "Solide", "cls": "purple", "main": "Résilience", "subs": []},
#             {
#                 "id": "curve3", "group": "Moyenne", "cls": "pink", "main": "",
#                 "subs": [
#                     {"label": "Communication", "score_key": "Communication et style relationnel"},
#                     {"label": "Résolution", "score_key": "Gestion des conflits"}
#                 ]
#             },
#             {"id": "curve4", "group": "À risque", "cls": "orange", "main": "Stabilité émotionnelle", "subs": []},
#             {"id": "curve5", "group": "Très fort", "cls": "red", "main": "Vision & valeurs", "subs": []},
#             {"id": "curve6", "group": "Excellente", "cls": "pink", "main": "Complémentarité", "subs": []},
#             {"id": "curve7", "group": "Limite basse", "cls": "purple", "main": "Rythme & org.", "subs": []},
#         ]
#
#         # Calcul des positions des sous-bulles
#         for grp in bubble_groups:
#             n = len(grp["subs"])
#             if n:
#                 centre, rayon, taille = 70, 70, 60
#                 for i, sub in enumerate(grp["subs"]):
#                     angle = math.radians(i * 360 / n)
#                     sub["left"] = centre + rayon * math.cos(angle) - taille / 2
#                     sub["top"] = centre + rayon * math.sin(angle) - taille / 2
#
#         # 8) Rendu final avec context complet
#         return render(request, "profiles/match_detail.html", {
#             "match": match,
#             "user": request.user,
#             "bar_chart_url": mark_safe(bar_chart_url),
#             "bubble_groups": bubble_groups,
#             "seeker_avatar_url": seeker_avatar_url,
#             "matched_avatar_url": matched_avatar_url,
#             "is_self_match": (match.profile.user_id == request.user.id),
#         })
#
#     except Exception as e:
#         logger.error(f"Erreur dans match_detail: {e}")
#         messages.error(request, "Erreur lors de l'affichage des détails du match")
#         return redirect("do_matching")
#
#
# def generate_alignment_scores(match):
#     """Génère les scores d'alignement via LLM avec fallback"""
#     default_scores = {
#         "Vision stratégique": 90,
#         "Complémentarité des rôles": 85,
#         "Communication et style relationnel": 60,
#         "Rythme et organisation du travail": 55,
#         "Stabilité émotionnelle": 40,
#         "Gestion des conflits": 60,
#         "Résilience et gestion du stress": 80,
#         "Alignement des valeurs": 75,
#         "Synergie potentielle": 70
#     }
#
#     # Si les scores existent déjà, les retourner
#     if hasattr(match, 'alignment_scores') and match.alignment_scores:
#         return match.alignment_scores
#
#     # Préparation du prompt pour Mistral
#     reasons_text = ""
#     if isinstance(match.match_reasons, (list, tuple)):
#         reasons_text = "\n".join(f"- {r}" for r in match.match_reasons)
#     else:
#         reasons_text = str(match.match_reasons)
#
#     prompt = f"""
# Tu es un expert en évaluation de synergie. Voici :
# - Score global de matching : {match.score:.0f}%
# - Raisons du matching :
# {reasons_text}
#
# Maintenant, répartis ce score global sur les domaines suivants sous forme de JSON,
# où chaque clé est un domaine et chaque valeur un pourcentage entier (0–100),
# et fais en sorte que la moyenne de tes pourcentages corresponde environ au score global.
#
# Domaines :
# Vision stratégique,
# Complémentarité des rôles,
# Communication et style relationnel,
# Rythme et organisation du travail,
# Stabilité émotionnelle,
# Gestion des conflits,
# Résilience et gestion du stress,
# Alignement des valeurs,
# Synergie potentielle.
#
# Retourne STRICTEMENT un seul objet JSON avec ces neuf clés et leurs valeurs.
# """.strip()
#
#     try:
#         # Appel au modèle LLM (Mistral via LangChain Ollama)
#         llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#         system = SystemMessagePromptTemplate.from_template(
#             "Tu ne dois renvoyer qu'un JSON de scores d'alignement."
#         )
#         human = HumanMessagePromptTemplate.from_template("{input}")
#         chat = ChatPromptTemplate.from_messages([system, human])
#         chain = chat | llm | StrOutputParser()
#
#         raw = chain.invoke({"input": prompt})
#         blocs = re.findall(r'(\{[\s\S]*?\})', raw)
#
#         if not blocs:
#             raise ValueError(f"Aucun JSON extrait de Mistral : {raw}")
#
#         payload = blocs[-1]
#         raw_scores = json.loads(payload)
#
#         alignment_scores = {}
#         for domain in default_scores:
#             val = raw_scores.get(domain, default_scores[domain])
#             try:
#                 num = int(re.search(r'\d+', str(val)).group())
#                 alignment_scores[domain] = max(0, min(100, num))
#             except:
#                 alignment_scores[domain] = default_scores[domain]
#
#         # Sauvegarde des scores dans le match
#         match.alignment_scores = alignment_scores
#         match.save()
#
#         return alignment_scores
#
#     except Exception as e:
#         logger.error(f"Erreur parsing alignment JSON : {e}")
#         return default_scores



# import base64
# import io
# import os
# import json
# import logging
# import re
# import time
# from typing import Dict, Any
# from urllib.parse import quote_plus
#
# from bson import ObjectId
# from bson.errors import InvalidId
# from django.conf import settings
# from django.contrib import messages
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, redirect, get_object_or_404
# from django.core.exceptions import ValidationError
# from bs4 import BeautifulSoup
# from matplotlib import pyplot as plt
# from selenium import webdriver
# from selenium.webdriver.common.by import By
# from selenium.webdriver.support.ui import WebDriverWait
# from selenium.webdriver.support import expected_conditions as EC
#
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import (
#     SystemMessagePromptTemplate,
#     HumanMessagePromptTemplate,
#     ChatPromptTemplate
# )
# from langchain_core.output_parsers import StrOutputParser
#
# from .models import LinkedInProfile, UserNeed, Match
# from .matching import ProfileMatcher
#
# logger = logging.getLogger(__name__)
# matcher = ProfileMatcher()
#
#
# def clean_json_field(field_data):
#     """Convertit / valide un champ JSON du scraper."""
#     if isinstance(field_data, str):
#         try:
#             return json.loads(field_data)
#         except json.JSONDecodeError:
#             return []
#     return field_data or []
#
#
# def format_match_reasons(reasons):
#     """Formate les raisons de matching pour l'affichage HTML."""
#     if not reasons:
#         return ""
#
#     if isinstance(reasons, str):
#         try:
#             reasons = json.loads(reasons)
#         except json.JSONDecodeError:
#             return reasons
#
#     if isinstance(reasons, list):
#         reasons_html = "<ul>"
#         for reason in reasons:
#             reasons_html += f"<li>{reason}</li>"
#         reasons_html += "</ul>"
#         return reasons_html
#
#     return str(reasons)
#
# from django.contrib.auth.forms import UserCreationForm
# from django.contrib.auth import login
#
# def signup(request):
#     if request.method == 'POST':
#         form = UserCreationForm(request.POST)
#         if form.is_valid():
#             user = form.save()
#             login(request, user)  # Connexion automatique après inscription
#             return redirect('express_need')
#     else:
#         form = UserCreationForm()
#     return render(request, 'registration/signup.html', {'form': form})
#
#
# @login_required
# def express_need(request):
#     if request.method == "POST":
#         request.session['need'] = {
#             "need_type": request.POST["need_type"],
#             "description": request.POST["description"],
#             "industry": request.POST.get("industry", ""),
#             "skills": [s.strip() for s in request.POST.get("skills", "").split(",") if s.strip()],
#         }
#         request.session['linkedin_url'] = request.POST["profile_url"].strip()
#         return redirect("linkedin_login")
#     return render(request, "profiles/express_need.html")
#
#
# @login_required
# def linkedin_login(request):
#     return redirect("linkedin_callback")
#
#
# @login_required
# def linkedin_callback(request):
#     if not request.session.get('linkedin_url'):
#         messages.error(request, "URL LinkedIn manquante.")
#         return redirect("express_need")
#
#     url = request.session['linkedin_url']
#
#     try:
#         # Vérifie si le profil existe déjà pour un autre utilisateur
#         existing = LinkedInProfile.objects.filter(profile_url=url).exclude(user=request.user).first()
#         if existing:
#             messages.warning(request,
#                            "Ce profil a déjà été enregistré par un autre utilisateur. "
#                            "Veuillez vous connecter à LinkedIn pour confirmer votre identité.")
#             return redirect("linkedin_force_login")
#
#         # Si le profil appartient déjà à cet utilisateur, on le réutilise
#         qs = LinkedInProfile.objects.filter(user=request.user, profile_url=url)
#         if qs.exists():
#             profile = qs.order_by("-id").first()
#             created = False
#         else:
#             # Scraping avec option pour forcer une nouvelle session si nécessaire
#             force_new = existing is not None  # Force une nouvelle session si le profil existe pour un autre user
#             scraper = LinkedInScraper(force_new_session=force_new)
#             data = scraper.scrape_profile(url)
#
#             defaults = {
#                 "name": data.get("name", ""),
#                 "headline": data.get("headline", ""),
#                 "about": data.get("about", ""),
#                 "experience": clean_json_field(data.get("experience")),
#                 "education": clean_json_field(data.get("education")),
#                 "avatar_url": data.get("avatar_url", ""),
#                 "skills": clean_json_field(data.get("skills")),
#                 "projects": clean_json_field(data.get("projects")),
#                 "summary": data.get("summary", ""),
#                 "raw_data": data,
#             }
#
#             profile, created = LinkedInProfile.objects.update_or_create(
#                 user=request.user,
#                 profile_url=url,
#                 defaults=defaults
#             )
#
#         request.session['profile_id'] = str(profile.id)
#         logger.info(f"LinkedInProfile {'créé' if created else 'réutilisé'} pour {request.user}")
#         return redirect("do_matching")
#
#     except Exception as e:
#         logger.error(f"Erreur lors du scraping LinkedIn: {str(e)}")
#         messages.error(request, f"Erreur lors de la récupération du profil LinkedIn: {str(e)}")
#         return redirect("express_need")
#
# from .models import UserNeed
# # @login_required
# # def do_matching(request):
# #     if not request.session.get('need') or not request.session.get('profile_id'):
# #         messages.warning(request, "Veuillez d'abord spécifier votre besoin et profil LinkedIn")
# #         return redirect("express_need")
# #
# #     try:
# #         # Création du besoin
# #         need_data = request.session['need']
# #         need = UserNeed.objects.create(
# #             user=request.user,
# #             need_type=need_data["need_type"],
# #             description=need_data["description"],
# #             industry=need_data["industry"],
# #             skills_needed=need_data["skills"]
# #         )
# #
# #         # Récupération du profil
# #         profile = get_object_or_404(
# #             LinkedInProfile,
# #             id=request.session['profile_id'],
# #             user=request.user
# #         )
# #
# #         # Recherche des correspondances
# #         candidates = LinkedInProfile.objects.exclude(id=profile.id)
# #         raw_matches = matcher.find_matches(profile, need, candidates, top_n=5)
# #
# #         # Formatage et sauvegarde des résultats
# #         saved_matches = []
# #         for match_data in raw_matches:
# #             try:
# #                 match = Match.objects.create(
# #                     seeker=request.user,
# #                     profile=match_data["profile"],
# #                     score=match_data.get("score", 0),
# #                     match_reasons=match_data.get("reasons", []),  # ✅ ici : on garde la vraie liste
# #                     fit_analysis=match_data.get("fit_analysis", ""),
# #                     status="PENDING"
# #                 )
# #                 saved_matches.append(match)
# #             except Exception as e:
# #                 logger.error(f"Erreur lors de la création du match: {str(e)}")
# #                 continue
# #
# #         # Conversion des objets en dictionnaires pour le template
# #         def profile_to_dict(p):
# #             return {
# #                 "id": p.id,
# #                 "name": p.name,
# #                 "headline": p.headline,
# #                 "about": p.about,
# #                 "profile_url": p.profile_url
# #             }
# #
# #         context = {
# #             "profile": profile_to_dict(profile),
# #             "need": {
# #                 "id": need.id,
# #                 "need_type": need.need_type,
# #                 "description": need.description,
# #                 "industry": need.industry,
# #                 "skills_needed": need.skills_needed
# #             },
# #             "matches": [{
# #                 "id": m.id,
# #                 "profile": profile_to_dict(m.profile),
# #                 "score": m.score,
# #                 "match_reasons": m.match_reasons,
# #                 "fit_analysis": m.fit_analysis,
# #                 "status": m.status
# #             } for m in saved_matches],
# #             "debug_mode": settings.DEBUG,
# #             "raw_matches": raw_matches if settings.DEBUG else None,
# #             "need_choices": UserNeed._meta.get_field('need_type').choices  # ✅ ajoute ceci
# #         }
# #
# #         return render(request, "profiles/match_interface.html", context)
# #
# #     except Exception as e:
# #         logger.error(f"Erreur dans do_matching: {str(e)}")
# #         messages.error(request, f"Une erreur est survenue lors de la recherche de correspondances: {str(e)}")
# #         return redirect("express_need")
#
#
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, redirect, get_object_or_404
# from django.contrib import messages
# import logging
#
# from .models import LinkedInProfile, UserNeed, Match
# from .matching import ProfileMatcher
#
#
# @login_required
# def do_matching(request):
#     if not request.session.get('need') or not request.session.get('profile_id'):
#         messages.warning(request, "Veuillez d'abord spécifier votre besoin et profil LinkedIn")
#         return redirect("express_need")
#
#     try:
#         # Récupération du besoin exprimé
#         need_data = request.session['need']
#         need = UserNeed.objects.create(
#             user=request.user,
#             need_type=need_data["need_type"],
#             description=need_data["description"],
#             industry=need_data["industry"],
#             skills_needed=need_data["skills"]
#         )
#
#         # Récupération du profil utilisateur (seeker)
#         profile = get_object_or_404(LinkedInProfile, id=request.session['profile_id'], user=request.user)
#
#         # 1. Profils candidats dans la base locale
#         candidates = list(LinkedInProfile.objects.exclude(id=profile.id))
#
#         # 2. Recherche live LinkedIn via scraping
#         scraper = LinkedInScraper()
#         keywords = f"{need.description} {' '.join(need.skills_needed)}"
#         live_profiles_data = scraper.search_profiles(keywords=keywords, max_profiles=5)
#
#         # Classe temporaire pour uniformiser les profils scrapés
#         class TempProfile:
#             def __init__(self, data):
#                 self.name = data.get("name", "")
#                 self.headline = data.get("headline", "")
#                 self.about = data.get("about", "")
#                 self.profile_url = data.get("url", "")
#                 self.avatar_url = data.get("avatar_url", "")
#
#         live_candidates = [TempProfile(d) for d in live_profiles_data]
#         print(f"Profils scrapés live LinkedIn : {len(live_candidates)} profils trouvés")
#
#         # 3. Fusion et déduplication des profils par URL
#         all_candidates_dict = {c.profile_url: c for c in candidates if c.profile_url}
#         for c in live_candidates:
#             if c.profile_url and c.profile_url not in all_candidates_dict:
#                 all_candidates_dict[c.profile_url] = c
#         all_candidates = list(all_candidates_dict.values())
#         print(f"Total candidats après fusion: {len(all_candidates)}")
#
#         # 4. Matching via LLM
#         raw_matches = matcher.find_matches(profile, need, all_candidates, top_n=5)
#         print(f"Nombre de correspondances trouvées: {len(raw_matches)}")
#
#         # 5. Sauvegarde des résultats en base
#         saved_matches = []
#         for match_data in raw_matches:
#             try:
#                 match = Match.objects.create(
#                     seeker=request.user,
#                     profile=match_data["profile"],
#                     score=match_data.get("score", 0),
#                     match_reasons=match_data.get("reasons", []),
#                     fit_analysis=match_data.get("fit_analysis", ""),
#                     status="PENDING"
#                 )
#                 saved_matches.append(match)
#             except Exception as e:
#                 logger.error(f"Erreur lors de la création du match: {str(e)}")
#                 continue
#
#         # 6. Préparation du contexte pour affichage
#         def profile_to_dict(p):
#             return {
#                 "id": getattr(p, "id", None),
#                 "name": p.name,
#                 "headline": p.headline,
#                 "about": p.about,
#                 "profile_url": p.profile_url
#             }
#
#         context = {
#             "profile": profile_to_dict(profile),
#             "need": {
#                 "id": need.id,
#                 "need_type": need.need_type,
#                 "description": need.description,
#                 "industry": need.industry,
#                 "skills_needed": need.skills_needed
#             },
#             "matches": [{
#                 "id": m.id,
#                 "profile": profile_to_dict(m.profile),
#                 "score": m.score,
#                 "match_reasons": m.match_reasons,
#                 "fit_analysis": m.fit_analysis,
#                 "status": m.status
#             } for m in saved_matches],
#             "debug_mode": settings.DEBUG if hasattr(settings, 'DEBUG') else False,
#             "raw_matches": raw_matches if (hasattr(settings, 'DEBUG') and settings.DEBUG) else None,
#             "need_choices": UserNeed._meta.get_field('need_type').choices
#         }
#         live_profiles_data = scraper.search_profiles(keywords=keywords, max_profiles=5)
#         logger.info(f"Profils scrapés live LinkedIn : {len(live_profiles_data)} profils trouvés")
#
#         return render(request, "profiles/match_interface.html", context)
#
#     except Exception as e:
#         logger.error(f"Erreur dans do_matching: {str(e)}")
#         messages.error(request, f"Une erreur est survenue lors de la recherche de correspondances: {str(e)}")
#         return redirect("express_need")
#
#
# @login_required
# def update_need(request, pk):
#     try:
#         need = get_object_or_404(UserNeed, id=pk, user=request.user)
#
#         if request.method == "POST":
#             need.need_type = request.POST.get("need_type", "")
#             need.description = request.POST.get("description", "")
#             need.industry = request.POST.get("industry", "")
#             skills = request.POST.get("skills", "")
#             need.skills_needed = [s.strip() for s in skills.split(",") if s.strip()]
#             need.save()
#
#             request.session['need'] = {
#                 "need_type": need.need_type,
#                 "description": need.description,
#                 "industry": need.industry,
#                 "skills": need.skills_needed
#             }
#             messages.success(request, "Besoin mis à jour avec succès.")
#             return redirect("do_matching")
#
#     except Exception as e:
#         logger.error(f"Erreur dans update_need: {str(e)}")
#         messages.error(request, "Erreur lors de la mise à jour du besoin")
#
#     return redirect("do_matching")
#
#
# @login_required
# def linkedin_force_login(request):
#     """Vue pour forcer une nouvelle connexion LinkedIn"""
#     if not request.session.get('linkedin_url'):
#         messages.error(request, "URL LinkedIn manquante.")
#         return redirect("express_need")
#
#     # Supprime le dossier de session Chrome existant
#     user_data_dir = os.path.join(settings.BASE_DIR, "linkedin_profile", "Default")
#     if os.path.exists(user_data_dir):
#         import shutil
#         shutil.rmtree(user_data_dir, ignore_errors=True)
#
#     return redirect("linkedin_callback")
#
#
# class LinkedInScraper:
#     """Scrape LinkedIn via session persistante + consolidation LLM."""
#
#     USER_DATA_DIR = os.path.join(settings.BASE_DIR, "linkedin_profile")
#
#     def __init__(self, force_new_session=False):
#         self.llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#         self.driver = None
#         self.force_new_session = force_new_session
#
#     def init_driver(self):
#         opts = webdriver.ChromeOptions()
#         opts.add_argument("--disable-blink-features=AutomationControlled")
#         opts.add_argument("--disable-webrtc")
#
#         # Si on force une nouvelle session ou en mode debug, on ne réutilise pas la session existante
#         if self.force_new_session or settings.DEBUG:
#             if os.path.exists(self.USER_DATA_DIR):
#                 import shutil
#                 shutil.rmtree(self.USER_DATA_DIR, ignore_errors=True)
#
#         os.makedirs(self.USER_DATA_DIR, exist_ok=True)
#         opts.add_argument(f"--user-data-dir={self.USER_DATA_DIR}")
#         if not settings.DEBUG:
#             opts.add_argument("--headless")  # version classique du headless
#
#         self.driver = webdriver.Chrome(options=opts)
#         self.driver.set_page_load_timeout(45)
#
#     ###########
#     def search_profiles(self, keywords: str, max_profiles=10) -> list[dict]:
#         self.init_driver()
#         self._login()
#
#         search_url = f"https://www.linkedin.com/search/results/people/?keywords={quote_plus(keywords)}"
#         self.driver.get(search_url)
#         time.sleep(5)  # attend bien le chargement complet
#
#         # Scroll vers le bas pour charger les profils
#         self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
#         time.sleep(3)
#
#         profiles = []
#         seen_urls = set()
#
#         # Sélecteur XPath pour tous les liens vers profils LinkedIn
#         profile_links = self.driver.find_elements(By.XPATH, "//a[contains(@href, '/in/')]")
#         print(f"Nombre de liens de profils trouvés : {len(profile_links)}")
#
#         for link in profile_links:
#             url = link.get_attribute("href")
#             if url and url not in seen_urls:
#                 seen_urls.add(url)
#                 try:
#                     profile_data = self.scrape_profile(url)
#                     profiles.append(profile_data)
#                     if len(profiles) >= max_profiles:
#                         break
#                 except Exception as e:
#                     logger.warning(f"Erreur scraping profil {url}: {e}")
#
#         self.driver.quit()
#         return profiles
#
#     ###########
#
#     def _login(self):
#         self.driver.get("https://www.linkedin.com/feed/")
#         time.sleep(2)
#
#         # ✅ Si déjà connecté, on continue directement
#         if "/feed" in self.driver.current_url:
#             print("✅ Déjà connecté à LinkedIn")
#             return
#
#         print("🔐 Connexion manuelle requise...")
#         self.driver.get("https://www.linkedin.com/login")
#
#         # ⏳ Attend que l’utilisateur se connecte manuellement (jusqu’à 2 min max)
#         try:
#             WebDriverWait(self.driver, 120).until(
#                 lambda d: "/feed" in d.current_url or "checkpoint" in d.current_url
#             )
#             print("✅ Connexion manuelle réussie")
#         except:
#             raise Exception("⛔ Temps écoulé : vous n'êtes pas connecté à LinkedIn.")
#
#     def scrape_profile(self, url: str) -> Dict[str, Any]:
#         try:
#             self.init_driver()
#             self._login()
#             self.driver.get(url)
#             WebDriverWait(self.driver, 30).until(
#                 EC.presence_of_element_located((By.TAG_NAME, "main"))
#             )
#             time.sleep(1)
#
#             soup = BeautifulSoup(self.driver.page_source, "html.parser")
#             main = soup.find("main")
#
#             # Extraction des données de base
#             profile_data = {
#                 "url": url,
#                 "name": "",
#                 "headline": "",
#                 "location": "",
#                 "about": "",
#                 "avatar_url": ""  # ✅ Initialisation ici
#             }
#
#             # Récupération de la photo de profil
#             # ✅ Versions alternatives à essayer pour attraper plus de cas
#             avatar_tag = (
#                     soup.select_one("img.pv-top-card-profile-picture__image") or
#                     soup.select_one("img.profile-photo-edit__preview") or
#                     soup.select_one("img.evi-image") or
#                     soup.find("img", {"class": lambda c: c and "profile" in c.lower()})
#             )
#
#             # ✅ Vérifie qu'on a bien une URL
#             if avatar_tag:
#                 avatar_src = avatar_tag.get("src") or avatar_tag.get("data-delayed-url")
#                 if avatar_src and avatar_src.startswith("https"):
#                     profile_data["avatar_url"] = avatar_src
#                 else:
#                     print("⚠️ Aucune URL d'image valide trouvée")
#             else:
#                 print("❌ Aucun tag <img> de profil trouvé")
#
#             # Extraction des sections principales
#             name_el = main.find("h1")
#             if name_el:
#                 profile_data["name"] = name_el.get_text(strip=True)
#
#             head_el = main.select_one("div.text-body-medium.break-words")
#             if head_el:
#                 profile_data["headline"] = head_el.get_text(strip=True)
#
#             loc_el = main.select_one("span.text-body-small.t-black--light")
#             if loc_el:
#                 profile_data["location"] = loc_el.get_text(strip=True)
#
#             about_sec = soup.find("section", {"id": "about"})
#             if about_sec:
#                 profile_data["about"] = about_sec.get_text(separator="\n", strip=True)
#
#             # Déplier les sections "Voir plus"
#             for xpath in ("//button[contains(text(),'See more')]", "//button[contains(text(),'Voir plus')]"):
#                 for btn in self.driver.find_elements(By.XPATH, xpath):
#                     try:
#                         btn.click()
#                         time.sleep(0.2)
#                     except:
#                         pass
#
#             # Extraction des sections pour le LLM
#             blocks = (
#                     main.find_all(
#                         lambda t: t.name in ("section", "div") and
#                                   any(c in t.get("class", []) for c in ("artdeco-card", "pv-profile-section"))
#                     ) or main.find_all(["section", "div"], recursive=False)
#             )
#
#             sections = []
#             for blk in blocks:
#                 txt = re.sub(r"\n+", "\n", blk.get_text(separator="\n", strip=True)).strip()
#                 if len(txt) > 50:
#                     sections.append(txt)
#
#             if not sections:
#                 raise ValueError("Aucune section valide trouvée dans le profil")
#
#             # Traitement par le LLM
#             details = self._process_llm(sections)
#             profile_data.update(details)
#
#             return profile_data
#
#         except Exception as e:
#             logger.error(f"Erreur lors du scraping: {str(e)}")
#             raise
#         finally:
#             if self.driver:
#                 self.driver.quit()
#
#     def _process_llm(self, sections):
#         data = {}
#         for sec in sections:
#             title = sec.split("\n", 1)[0][:50]
#             prompt = f"""
# Extract key information from this LinkedIn profile section.
# Return ONLY a JSON object.
#
# Section Title: {title}
# Content:
# {sec}
# """
#             raw = self._ask(prompt)
#             try:
#                 data[title] = json.loads(raw)
#             except:
#                 data[title] = {"raw_text": sec}
#
#         schema = {
#             "experience": [], "education": [],
#             "skills": [], "projects": [], "summary": ""
#         }
#
#         consolidation = f"""
# Combine into JSON matching this schema, return only JSON:
# {json.dumps(schema, ensure_ascii=False)}
#
# Sections Data:
# {json.dumps(data, ensure_ascii=False)}
# """
#         combined = self._ask(consolidation)
#         all_objs = re.findall(r"(\{[\s\S]*?\})", combined)
#         payload = all_objs[-1] if all_objs else combined
#
#         try:
#             return json.loads(payload)
#         except Exception:
#             logger.error("Échec de l'analyse JSON du LLM:\n%s", combined)
#             return schema
#
#     def _ask(self, prompt: str) -> str:
#         system = SystemMessagePromptTemplate.from_template(
#             "You are a professional LinkedIn profile data extractor."
#         )
#         human = HumanMessagePromptTemplate.from_template("{input}")
#         chat = ChatPromptTemplate.from_messages([system, human])
#         chain = chat | self.llm | StrOutputParser()
#         return chain.invoke({"input": prompt})
#
#
# #####################################
# import matplotlib
# matplotlib.use('Agg')  # essentiel pour éviter RuntimeError avec tkinter
#
# import matplotlib.pyplot as plt
# import io
# import base64
# import math
#
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
# from .models import Match
#
#
# def generate_alignment_chart(scores: dict) -> str:
#     fig, ax = plt.subplots(figsize=(9, 6))
#     labels = list(scores.keys())
#     values = list(scores.values())
#
#     bars = ax.barh(labels, values, color="#A259FF", alpha=0.6)
#     for bar, score in zip(bars, values):
#         ax.text(
#             bar.get_width() + 1,
#             bar.get_y() + bar.get_height() / 2,
#             f"{score}%",
#             va='center', fontsize=10
#         )
#
#     ax.set_xlim(0, 100)
#     ax.set_xlabel("Alignement (%)")
#     ax.set_title(f"Alignment Score – Vous & {labels[0].split()[0]}", fontsize=13, weight='bold')
#     ax.invert_yaxis()
#     plt.tight_layout()
#
#     buffer = io.BytesIO()
#     plt.savefig(buffer, format='png')
#     buffer.seek(0)
#     encoded = base64.b64encode(buffer.read()).decode('utf-8')
#     plt.close(fig)
#     return f"data:image/png;base64,{encoded}"
#
#
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
# import math
#
# from urllib.parse import quote_plus
#
# from urllib.parse import quote_plus
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
# from django.utils.safestring import mark_safe
# import math
#
# from .models import Match, LinkedInProfile
#
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
# from django.utils.safestring import mark_safe
# import math
#
# from .models import Match, LinkedInProfile
#
# import requests
# from django.http import HttpResponse
# from django.views.decorators.http import require_GET
#
# from django.urls import reverse
# from urllib.parse import quote_plus
# import requests
# from django.views.decorators.http import require_GET
# from django.http import HttpResponse
#
# @require_GET
# def proxy_image(request):
#     image_url = request.GET.get('url')
#     if not image_url:
#         return HttpResponse(status=400)
#
#     try:
#         response = requests.get(image_url, headers={"User-Agent": "Mozilla/5.0"})
#         if response.status_code == 200:
#             return HttpResponse(response.content, content_type="image/jpeg")
#         return HttpResponse(status=response.status_code)
#     except Exception as e:
#         return HttpResponse(status=500)
#
# # @login_required
# # def match_detail(request, match_id):
# #     match = get_object_or_404(Match, id=match_id, seeker=request.user)
# #
# #     # Seeker avatar (toujours l'utilisateur connecté)
# #     seeker_profile = LinkedInProfile.objects.filter(user=request.user).order_by('-id').first()
# #     seeker_avatar_url = seeker_profile.avatar_url if seeker_profile and seeker_profile.avatar_url else ""
# #     if seeker_avatar_url:
# #         seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_avatar_url)}"
# #
# #     # Matched avatar (toujours le profil matché)
# #     matched_avatar_url = match.profile.avatar_url or ""
# #     if matched_avatar_url:
# #         matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(matched_avatar_url)}"
# #
# #     print("✅ Seeker photo:", seeker_avatar_url)
# #     print("✅ Matched photo:", matched_avatar_url)
# #
# #     # Scores par défaut
# #     if not match.alignment_scores:
# #         match.alignment_scores = {
# #             "Vision stratégique": 90,
# #             "Complémentarité des rôles": 85,
# #             "Communication et style relationnel": 60,
# #             "Rythme et organisation du travail": 55,
# #             "Stabilité émotionnelle": 40,
# #             "Gestion des conflits": 60,
# #             "Résilience et gestion du stress": 80,
# #             "Alignement des valeurs": 75,
# #             "Synergie potentielle": 70
# #         }
# #         match.save()
# #
# #     bar_chart_url = generate_alignment_chart(match.alignment_scores)
# #
# #     # Bulles
# #     bubble_groups = [
# #         {"id": "curve1", "group": "Prometteuse", "cls": "grey", "main": "Synergie globale", "subs": []},
# #         {"id": "curve2", "group": "Solide", "cls": "purple", "main": "Résilience", "subs": []},
# #         {
# #             "id": "curve3", "group": "Moyenne", "cls": "pink", "main": "",
# #             "subs": [
# #                 {"label": "Communication", "score_key": "Communication et style relationnel"},
# #                 {"label": "Résolution", "score_key": "Gestion des conflits"}
# #             ]
# #         },
# #         {"id": "curve4", "group": "À risque", "cls": "orange", "main": "Stabilité émotionnelle", "subs": []},
# #         {"id": "curve5", "group": "Très fort", "cls": "red", "main": "Vision & valeurs", "subs": []},
# #         {"id": "curve6", "group": "Excellente", "cls": "pink", "main": "Complémentarité", "subs": []},
# #         {"id": "curve7", "group": "Limite basse", "cls": "purple", "main": "Rythme & org.", "subs": []},
# #     ]
# #
# #     for grp in bubble_groups:
# #         n = len(grp["subs"])
# #         if n:
# #             centre, rayon, taille = 70, 70, 60
# #             for i, sub in enumerate(grp["subs"]):
# #                 angle = math.radians(i * 360 / n)
# #                 sub["left"] = centre + rayon * math.cos(angle) - taille / 2
# #                 sub["top"] = centre + rayon * math.sin(angle) - taille / 2
# #
# #     return render(request, "profiles/match_detail.html", {
# #         "match": match,
# #         "user": request.user,
# #         "bar_chart_url": mark_safe(bar_chart_url),
# #         "bubble_groups": bubble_groups,
# #         "seeker_avatar_url": seeker_avatar_url,
# #         "matched_avatar_url": matched_avatar_url,
# #         "is_self_match": match.profile.user.id == request.user.id  # Ajout pour vérifier si c'est un auto-match
# #     })
#
#
# import json
# import math
# import logging
# import re
# from urllib.parse import quote_plus
#
# from django.urls import reverse
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
#
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import (
#     SystemMessagePromptTemplate,
#     HumanMessagePromptTemplate,
#     ChatPromptTemplate
# )
# from langchain_core.output_parsers import StrOutputParser
#
# from .models import Match, LinkedInProfile
#
#
#
#
# import json
# import math
# import logging
# import re
# from urllib.parse import quote_plus
#
# from django.urls import reverse
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
#
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import (
#     SystemMessagePromptTemplate,
#     HumanMessagePromptTemplate,
#     ChatPromptTemplate
# )
# from langchain_core.output_parsers import StrOutputParser
#
# from .models import Match, LinkedInProfile
#
# from django.shortcuts import render, get_object_or_404, reverse
# from django.contrib.auth.decorators import login_required
# from urllib.parse import quote_plus
# import json, re, math, logging
#
# from .models import Match, LinkedInProfile
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
#
# logger = logging.getLogger(__name__)
#
# @login_required
# def match_detail(request, match_id):
#     # 1) Récupération du match pour l'utilisateur connecté (seeker)
#     match = get_object_or_404(Match, id=match_id, seeker=request.user)
#
#     # 2) Récupération du LinkedInProfile du seeker (utilisateur connecté)
#     seeker_profile = LinkedInProfile.objects.filter(user=request.user).order_by('id').first()
#     if seeker_profile:
#         print("✅ Seeker profile found:", seeker_profile)
#     else:
#         seeker_profile = None
#         print("⚠️ No seeker profile found")
#
#     # 3) Construction URL avatar seeker
#     seeker_avatar_url = ""
#     if seeker_profile and seeker_profile.avatar_url:
#         seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_profile.avatar_url)}"
#         print("✅ Seeker avatar URL:", seeker_avatar_url)
#
#     # 4) Construction URL avatar matched profile
#     matched_avatar_url = ""
#     if match.profile.avatar_url:
#         matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(match.profile.avatar_url)}"
#         print("✅ Matched avatar URL:", matched_avatar_url)
#
#     # 5) Préparation du prompt Mistral (idem)
#     reasons_text = ""
#     if isinstance(match.match_reasons, (list, tuple)):
#         reasons_text = "\n".join(f"- {r}" for r in match.match_reasons)
#     else:
#         reasons_text = str(match.match_reasons)
#
#     prompt = f"""
# Tu es un expert en évaluation de synergie. Voici :
# - Score global de matching : {match.score:.0f}%
# - Raisons du matching :
# {reasons_text}
#
# Maintenant, répartis ce score global sur les domaines suivants sous forme de JSON,
# où chaque clé est un domaine et chaque valeur un pourcentage entier (0–100),
# et fais en sorte que la moyenne de tes pourcentages corresponde environ au score global.
#
# Domaines :
# Vision stratégique,
# Complémentarité des rôles,
# Communication et style relationnel,
# Rythme et organisation du travail,
# Stabilité émotionnelle,
# Gestion des conflits,
# Résilience et gestion du stress,
# Alignement des valeurs,
# Synergie potentielle.
#
# Retourne STRICTEMENT un seul objet JSON avec ces neuf clés et leurs valeurs.
# """.strip()
#
#     # 6) Appel au modèle LLM (Mistral via LangChain Ollama)
#     llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#     system = SystemMessagePromptTemplate.from_template(
#         "Tu ne dois renvoyer qu'un JSON de scores d'alignement."
#     )
#     human  = HumanMessagePromptTemplate.from_template("{input}")
#     chat   = ChatPromptTemplate.from_messages([system, human])
#     chain  = chat | llm | StrOutputParser()
#
#     default_scores = {
#         "Vision stratégique": 90,
#         "Complémentarité des rôles": 85,
#         "Communication et style relationnel": 60,
#         "Rythme et organisation du travail": 55,
#         "Stabilité émotionnelle": 40,
#         "Gestion des conflits": 60,
#         "Résilience et gestion du stress": 80,
#         "Alignement des valeurs": 75,
#         "Synergie potentielle": 70
#     }
#
#     try:
#         raw = chain.invoke({"input": prompt})
#         blocs = re.findall(r'(\{[\s\S]*?\})', raw)
#         if not blocs:
#             raise ValueError(f"Aucun JSON extrait de Mistral : {raw}")
#         payload = blocs[-1]
#         raw_scores = json.loads(payload)
#
#         alignment_scores = {}
#         for domain in default_scores:
#             val = raw_scores.get(domain, default_scores[domain])
#             try:
#                 num = int(re.search(r'\d+', str(val)).group())
#                 alignment_scores[domain] = max(0, min(100, num))
#             except:
#                 alignment_scores[domain] = default_scores[domain]
#
#     except Exception as e:
#         logger.error("Erreur parsing alignment JSON : %s", e)
#         alignment_scores = default_scores
#
#     # 7) Génération du graphique d’alignement (fonction externe)
#     bar_chart_url = generate_alignment_chart(alignment_scores)
#
#     # 8) Préparation des bulles (inchangé)
#     bubble_groups = [
#         {"id":"curve1","group":"Prometteuse","cls":"grey","main":"Synergie globale","subs":[]},
#         {"id":"curve2","group":"Solide","cls":"purple","main":"Résilience","subs":[]},
#         {"id":"curve3","group":"Moyenne","cls":"pink","main":"",
#          "subs":[
#              {"label":"Communication","score_key":"Communication et style relationnel"},
#              {"label":"Résolution","score_key":"Gestion des conflits"}
#          ]},
#         {"id":"curve4","group":"À risque","cls":"orange","main":"Stabilité émotionnelle","subs":[]},
#         {"id":"curve5","group":"Très fort","cls":"red","main":"Vision & valeurs","subs":[]},
#         {"id":"curve6","group":"Excellente","cls":"pink","main":"Complémentarité","subs":[]},
#         {"id":"curve7","group":"Limite basse","cls":"purple","main":"Rythme & org.","subs":[]},
#     ]
#     for grp in bubble_groups:
#         n = len(grp["subs"])
#         if n:
#             c, r, t = 70, 70, 60
#             for i, sub in enumerate(grp["subs"]):
#                 angle = math.radians(i * 360 / n)
#                 sub["left"] = c + r * math.cos(angle) - t/2
#                 sub["top"]  = c + r * math.sin(angle) - t/2
#
#     # 9) Rendu final avec context complet
#     return render(request, "profiles/match_detail.html", {
#         "match": match,
#         "user": request.user,
#         "bar_chart_url": bar_chart_url,
#         "bubble_groups": bubble_groups,
#         "seeker_avatar_url": seeker_avatar_url,
#         "matched_avatar_url": matched_avatar_url,
#         "is_self_match": (match.profile.user_id == request.user.id),
#     })
#



# @login_required
# def match_detail(request, match_id):
#     # 1) Récupération du match
#     match = get_object_or_404(Match, id=match_id, seeker=request.user)
#
#     # Récupération du profil LinkedIn du seeker (utilisateur connecté)
#     try:
#         seeker_profile = LinkedInProfile.objects.filter(user=request.user).order_by('id').first()
#     except LinkedInProfile.DoesNotExist:
#         seeker_profile = None
#
#     # Construction URL avatar seeker
#     seeker_avatar_url = ""
#     if seeker_profile and seeker_profile.avatar_url:
#         seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_profile.avatar_url)}"
#
#     # Construction URL avatar matched profile
#     matched_avatar_url = ""
#     if match.profile.avatar_url:
#         matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(match.profile.avatar_url)}"
#
#     # 3) Prompt pour Mistral – on y injecte aussi le score global et les raisons du matching
#     reasons_text = ""
#     if isinstance(match.match_reasons, (list, tuple)):
#         reasons_text = "\n".join(f"- {r}" for r in match.match_reasons)
#     else:
#         reasons_text = str(match.match_reasons)
#
#     prompt = f"""
# Tu es un expert en évaluation de synergie. Voici :
# - Score global de matching : {match.score:.0f}%
# - Raisons du matching :
# {reasons_text}
#
# Maintenant, répartis ce score global sur les domaines suivants sous forme de JSON,
# où chaque clé est un domaine et chaque valeur un pourcentage entier (0–100),
# et fais en sorte que la moyenne de tes pourcentages corresponde environ au score global.
#
# Domaines :
# Vision stratégique,
# Complémentarité des rôles,
# Communication et style relationnel,
# Rythme et organisation du travail,
# Stabilité émotionnelle,
# Gestion des conflits,
# Résilience et gestion du stress,
# Alignement des valeurs,
# Synergie potentielle.
#
# Retourne STRICTEMENT un seul objet JSON avec ces neuf clés et leurs valeurs.
# """.strip()
#
#     # 4) Invocation Mistral via LangChain-Ollama
#     llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#     system = SystemMessagePromptTemplate.from_template(
#         "Tu ne dois renvoyer qu'un JSON de scores d'alignement."
#     )
#     human  = HumanMessagePromptTemplate.from_template("{input}")
#     chat   = ChatPromptTemplate.from_messages([system, human])
#     chain  = chat | llm | StrOutputParser()
#
#     # Valeurs par défaut en fallback
#     default_scores = {
#         "Vision stratégique": 90,
#         "Complémentarité des rôles": 85,
#         "Communication et style relationnel": 60,
#         "Rythme et organisation du travail": 55,
#         "Stabilité émotionnelle": 40,
#         "Gestion des conflits": 60,
#         "Résilience et gestion du stress": 80,
#         "Alignement des valeurs": 75,
#         "Synergie potentielle": 70
#     }
#
#     try:
#         raw = chain.invoke({"input": prompt})
#         blocs = re.findall(r'(\{[\s\S]*?\})', raw)
#         if not blocs:
#             raise ValueError(f"Aucun JSON extrait de Mistral : {raw}")
#         payload = blocs[-1]
#         raw_scores = json.loads(payload)
#
#         # Nettoyage et conversion en int 0–100
#         alignment_scores = {}
#         for domain in default_scores:
#             val = raw_scores.get(domain, default_scores[domain])
#             try:
#                 num = int(re.search(r'\d+', str(val)).group())
#                 alignment_scores[domain] = max(0, min(100, num))
#             except:
#                 alignment_scores[domain] = default_scores[domain]
#
#     except Exception as e:
#         logger.error("Erreur parsing alignment JSON : %s", e)
#         alignment_scores = default_scores
#
#     # 5) Sauvegarde et génération du bar chart
#     match.alignment_scores = alignment_scores
#     match.save()
#     bar_chart_url = generate_alignment_chart(alignment_scores)
#
#     # 6) Préparation des bulles (inchangé)
#     bubble_groups = [
#         {"id":"curve1","group":"Prometteuse","cls":"grey","main":"Synergie globale","subs":[]},
#         {"id":"curve2","group":"Solide","cls":"purple","main":"Résilience","subs":[]},
#         {"id":"curve3","group":"Moyenne","cls":"pink","main":"",
#          "subs":[
#              {"label":"Communication","score_key":"Communication et style relationnel"},
#              {"label":"Résolution","score_key":"Gestion des conflits"}
#          ]},
#         {"id":"curve4","group":"À risque","cls":"orange","main":"Stabilité émotionnelle","subs":[]},
#         {"id":"curve5","group":"Très fort","cls":"red","main":"Vision & valeurs","subs":[]},
#         {"id":"curve6","group":"Excellente","cls":"pink","main":"Complémentarité","subs":[]},
#         {"id":"curve7","group":"Limite basse","cls":"purple","main":"Rythme & org.","subs":[]},
#     ]
#     for grp in bubble_groups:
#         n = len(grp["subs"])
#         if n:
#             c, r, t = 70, 70, 60
#             for i, sub in enumerate(grp["subs"]):
#                 angle = math.radians(i * 360 / n)
#                 sub["left"] = c + r * math.cos(angle) - t/2
#                 sub["top"]  = c + r * math.sin(angle) - t/2
#
#     # 7) Rendu final
#     return render(request, "profiles/match_detail.html", {
#         "match": match,
#         "user": request.user,
#         "bar_chart_url": bar_chart_url,
#         "bubble_groups": bubble_groups,
#         "seeker_avatar_url": seeker_avatar_url,
#         "matched_avatar_url": matched_avatar_url,
#         "is_self_match": (match.profile.user_id == request.user.id),
#     })





# import json
# import math
# import logging
# import re
# from urllib.parse import quote_plus
#
# from django.urls import reverse
# from django.utils.safestring import mark_safe
# from django.contrib.auth.decorators import login_required
# from django.shortcuts import render, get_object_or_404
#
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
#
# from .models import Match, LinkedInProfile
#
#
#
#
# def extract_json(raw: str):
#     """
#     Récupère le dernier bloc JSON {...} ou [...] dans la réponse.
#     """
#     blocs = re.findall(r'(\{[\s\S]*?\}|\[[\s\S]*?\])', raw)
#     if not blocs:
#         raise ValueError("Aucun JSON trouvé dans la réponse LLM")
#     return blocs[-1]
#
#
# @login_required
# def match_detail(request, match_id):
#     # 1) Récupération du match
#     match = get_object_or_404(Match, id=match_id, seeker=request.user)
#
#     # 2) Avatars
#     seeker_profile = (
#         LinkedInProfile.objects
#         .filter(user=request.user)
#         .exclude(pk=match.profile.pk)
#         .order_by('id')
#         .first()
#     )
#     seeker_avatar_url = ""
#     if seeker_profile and seeker_profile.avatar_url:
#         seeker_avatar_url = reverse('proxy_image') + f"?url={quote_plus(seeker_profile.avatar_url)}"
#
#     matched_avatar_url = ""
#     if match.profile.avatar_url:
#         matched_avatar_url = reverse('proxy_image') + f"?url={quote_plus(match.profile.avatar_url)}"
#
#     # 3) Appel Mistral → scores d’alignement
#     prompt_scores = f"""
# Retourne *uniquement* un objet JSON dont les clés sont :
# Vision stratégique, Complémentarité des rôles, Communication et style relationnel,
# Rythme et organisation du travail, Stabilité émotionnelle, Gestion des conflits,
# Résilience et gestion du stress, Alignement des valeurs, Synergie potentielle
#
# et dont les valeurs sont des entiers (0–100) évaluant l'alignement entre
# « {request.user.get_full_name()} » et « {match.profile.name} ».
# """
#     llm = ChatOllama(base_url="http://localhost:11434", model="mistral")
#     system = SystemMessagePromptTemplate.from_template("Tu renvoies seulement le JSON demandé.")
#     human = HumanMessagePromptTemplate.from_template("{input}")
#     chat = ChatPromptTemplate.from_messages([system, human])
#     chain = chat | llm | StrOutputParser()
#
#     # Valeurs par défaut si échec
#     default_scores = {
#         "Vision stratégique": 90,
#         "Complémentarité des rôles": 85,
#         "Communication et style relationnel": 60,
#         "Rythme et organisation du travail": 55,
#         "Stabilité émotionnelle": 40,
#         "Gestion des conflits": 60,
#         "Résilience et gestion du stress": 80,
#         "Alignement des valeurs": 75,
#         "Synergie potentielle": 70
#     }
#
#     try:
#         raw = chain.invoke({"input": prompt_scores})
#         js = extract_json(raw)
#         alignment_scores = json.loads(js)
#     except Exception as e:
#         logger.error("Erreur alignment JSON: %s", e)
#         alignment_scores = match.alignment_scores or default_scores
#
#     # Sauvegarde + bar chart
#     match.alignment_scores = alignment_scores
#     match.save()
#     bar_chart_url = generate_alignment_chart(alignment_scores)
#
#     # 4) Préparation des bulles
#     #   On définit d’abord la config statique des groupes
#     bubble_groups = [
#         {"group": "Prometteuse", "cls": "grey",   "domain": "Synergie potentielle", "subs": []},
#         {"group": "Solide",      "cls": "purple", "domain": "Résilience et gestion du stress", "subs": []},
#         {"group": "Moyenne",     "cls": "pink",   "domain": None, "subs": [
#             {"label":"Communication",        "score_key":"Communication et style relationnel"},
#             {"label":"Résolution de conflits","score_key":"Gestion des conflits"}
#         ]},
#         {"group": "À risque",    "cls": "orange", "domain": "Stabilité émotionnelle", "subs": []},
#         {"group": "Très fort",   "cls": "red",    "domain": "Vision stratégique", "subs": []},
#         {"group": "Excellente",  "cls": "rose",   "domain": "Complémentarité des rôles", "subs": []},
#         {"group": "Limite basse","cls": "violet", "domain": "Rythme et organisation du travail", "subs": []},
#     ]
#
#     # Paramètres de taille
#     MAX_MAIN = 180    # diamètre maxi bulle principale
#     MAX_SUB  =  60    # diamètre maxi sous-bulle
#
#     # 5) On calcule size & positions
#     for grp in bubble_groups:
#         # 5a) Taille de la bulle principale
#         if grp["domain"]:
#             score = alignment_scores.get(grp["domain"], default_scores[grp["domain"]])
#             grp["size"] = int(score * MAX_MAIN / 100)
#         else:
#             # "Moyenne" : taille fixe max
#             grp["size"] = MAX_MAIN
#
#         # 5b) Sous-bulles
#         if grp["subs"]:
#             # on centre autour de la bulle
#             for i, sub in enumerate(grp["subs"]):
#                 sc = alignment_scores.get(sub["score_key"], default_scores[sub["score_key"]])
#                 sub["size"] = int(sc * MAX_SUB / 100)
#                 # position sur un cercle :
#                 angle = math.radians( i * 360 / len(grp["subs"]) )
#                 r = (grp["size"] - sub["size"]) / 2
#                 cx = grp["size"] / 2
#                 cy = grp["size"] / 2
#                 sub["left"] = cx + r * math.cos(angle) - sub["size"]/2
#                 sub["top"]  = cy + r * math.sin(angle) - sub["size"]/2
#
#     # 6) On rend
#     return render(request, "profiles/match_detail.html", {
#         "match": match,
#         "user": request.user,
#         "bar_chart_url": bar_chart_url,
#         "bubble_groups": bubble_groups,
#         "seeker_avatar_url": seeker_avatar_url,
#         "matched_avatar_url": matched_avatar_url,
#         "is_self_match": (match.profile.user_id == request.user.id),
#     })
