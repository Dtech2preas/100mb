import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup


BASE_URL = "https://www.education.gov.za/"
INDEX_URL = urljoin(
    BASE_URL,
    "Curriculum/NationalSeniorCertificate(NSC)Examinations/NSCPastExaminationpapers.aspx",
)
JSON_FILE = Path(__file__).with_name("papers.json")
YEAR = re.compile(r"\b20\d{2}\b")
SESSION = re.compile(r"May/June|Feb/March|Oct/Nov|November", re.IGNORECASE)


def fetch_page(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser"), response.url


def get_year_pages():
    soup, url = fetch_page(INDEX_URL)
    pages = []
    for anchor in soup.select("#dnn_ctr1741_Links_lstLinks a[href]"):
        href = anchor["href"]
        target = parse_qs(urlsplit(href).query).get("link", [href])[0].strip()
        if target.isdigit():
            target = f"/Default.aspx?tabid={target}"
        pages.append((anchor.get_text(" ", strip=True), urljoin(url, target)))
    if not pages:
        raise ValueError("No past-paper collections found on the DBE index")
    return pages


def file_ticket(url):
    return parse_qs(urlsplit(url).query).get("fileticket", [None])[0]


def extract_papers_from_page(page):
    collection, url = page
    soup, url = fetch_page(url)
    grade = re.search(r"Grade (?:10|11) Common Paper", collection)
    session = SESSION.search(collection)
    year = YEAR.search(collection)
    suffix = collection
    if session and year:
        suffix = f"{session[0]} {year[0]}"
    elif year and collection.startswith(year[0]):
        suffix = f"{collection[year.end():].strip()} {year[0]}"

    papers = {}
    for anchor in soup.select('a[href*="fileticket"]'):
        name = anchor.get_text(" ", strip=True)
        if not name or name.lower() == "download":
            continue  # Each DBE table row also links the same file as “Download”.
        href = urljoin(url, anchor["href"])
        ticket = file_ticket(href)
        if not ticket:
            continue

        module = anchor.find_parent(class_="DnnModule")
        heading = module.select_one(".eds_containerTitle") if module else None
        subject = heading.get_text(" ", strip=True) if heading else ""
        paper_suffix = suffix
        if grade:
            paper_year = YEAR.search(name) or YEAR.search(subject)
            if paper_year:
                paper_suffix = f"{grade[0]} {paper_year[0]}"
                name = re.sub(r"^20\d{2}:\s*", "", name)
                subject = YEAR.sub("", subject).strip(": -")
        if subject and not name.casefold().startswith(subject.casefold()):
            name = f"{subject} {name}"
        papers.setdefault(ticket, {"name": f"{name} {paper_suffix}", "file": href})

    if not papers:
        raise ValueError(f"No papers found for {collection}: {url}")
    return papers


def main():
    existing = json.loads(JSON_FILE.read_text(encoding="utf-8")) if JSON_FILE.exists() else []
    scraped = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for papers in pool.map(extract_papers_from_page, get_year_pages()):
            for ticket, paper in papers.items():
                scraped.setdefault(ticket, paper)

    existing_tickets = {file_ticket(paper["file"]) for paper in existing}
    new_papers = [paper for ticket, paper in scraped.items() if ticket not in existing_tickets]

    # Fix legacy common-paper labels that used the whole collection's year range.
    relabeled = 0
    for paper in existing:
        if paper["name"].endswith((
            "Grade 10 Common Paper (2015-2018)",
            "Grade 11 Common Paper (2015-2018)",
        )):
            source = scraped.get(file_ticket(paper["file"]))
            if source and not source["name"].endswith("(2015-2018)"):
                paper["name"] = source["name"]
                relabeled += 1

    if new_papers or relabeled:
        existing.extend(new_papers)
        JSON_FILE.write_text(json.dumps(existing, indent=4) + "\n", encoding="utf-8")
    print(f"Added {len(new_papers)} missing files and corrected {relabeled} common-paper labels.")


if __name__ == "__main__":
    main()
