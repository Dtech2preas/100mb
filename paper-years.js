function getPaperYear(paper) {
  return (paper.name || '').match(/\b20\d{2}$/)?.[0] || '';
}

function populatePaperYears(papers) {
  const yearFilter = document.getElementById('year-filter');
  const selectedYear = yearFilter.value;
  const years = [...new Set(papers.map(getPaperYear).filter(Boolean))].sort().reverse();

  yearFilter.options.length = 1;
  years.forEach(year => yearFilter.add(new Option(year, year)));
  yearFilter.value = years.includes(selectedYear) ? selectedYear : '';
}
