const DATA_FILES = ['clubs.json', 'rosters.json', 'matches.json', 'details.json', 'predictions.json'];
const state = { matches: [], rosters: {}, predictions: {}, filter: 'all', search: '' };
const $ = selector => document.querySelector(selector);

async function fetchJson(file) {
  const url = new URL(file, document.baseURI);
  url.searchParams.set('t', Date.now().toString());
  try {
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`${file}: ${message}`, { cause: error });
  }
}

function formatDate(value) {
  if (!value) return 'Datum zatím není určeno';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat('cs-CZ', {
    dateStyle: 'medium',
    timeStyle: value.includes('T') ? 'short' : undefined
  }).format(date);
}

function probabilityText(prediction) {
  if (!prediction) return '';
  const home = Number(prediction.homeWinProb);
  const draw = Number(prediction.drawProb);
  const away = Number(prediction.awayWinProb);
  if (![home, draw, away].every(Number.isFinite)) return '';
  return `Tip ${Math.round(home * 100)} % · remíza ${Math.round(draw * 100)} % · ${Math.round(away * 100)} %`;
}

function currentMatchStatus(match) {
  if (match.isLive) return 'live';
  if (match.isFinished) return 'finished';
  return 'upcoming';
}

function createMatchRow(match) {
  const row = document.createElement('article');
  row.className = 'match-row';

  const date = document.createElement('div');
  date.className = 'match-date';
  date.textContent = formatDate(match.playedAt);

  const teams = document.createElement('div');
  teams.className = 'teams';
  const home = document.createElement('span');
  home.textContent = match.home || 'Domácí';
  const vs = document.createElement('span');
  vs.className = 'vs';
  vs.textContent = 'vs';
  const away = document.createElement('span');
  away.textContent = match.away || 'Hosté';
  teams.append(home, vs, away);

  const score = document.createElement('div');
  score.className = 'score';
  score.textContent = match.score || '—';

  const meta = document.createElement('div');
  meta.className = 'match-meta';
  const competition = document.createElement('span');
  competition.className = 'competition';
  competition.textContent = match.soutezName || match.soutezId || `Sezóna ${match.season || ''}`;
  const status = document.createElement('span');
  const matchStatus = currentMatchStatus(match);
  status.className = `badge${matchStatus === 'live' ? ' live' : ''}`;
  status.textContent = matchStatus === 'live' ? 'ŽIVĚ' : matchStatus === 'finished' ? 'Odehráno' : 'Čeká se';
  meta.append(competition, status);

  const prediction = probabilityText(state.predictions.upcomingMatches?.[String(match.id)]);
  if (prediction && matchStatus !== 'finished') {
    const tip = document.createElement('div');
    tip.className = 'prediction-cell';
    tip.textContent = prediction;
    meta.append(tip);
  }

  row.append(date, teams, score, meta);
  return row;
}

function renderMatches() {
  const list = $('#matches');
  list.replaceChildren();
  const filtered = state.matches.filter(match => {
    const status = currentMatchStatus(match);
    if (state.filter !== 'all' && state.filter !== status) return false;
    const haystack = `${match.home || ''} ${match.away || ''} ${match.soutezName || ''} ${match.soutezId || ''}`.toLocaleLowerCase('cs');
    return haystack.includes(state.search.toLocaleLowerCase('cs'));
  });

  filtered.sort((a, b) => {
    if (a.isLive !== b.isLive) return a.isLive ? -1 : 1;
    return String(a.playedAt || '').localeCompare(String(b.playedAt || ''));
  });

  if (!filtered.length) {
    const message = document.createElement('p');
    message.className = 'empty';
    message.textContent = state.matches.length
      ? 'Tomuto filtru neodpovídají žádná utkání.'
      : 'Zatím nejsou k dispozici žádná utkání. Počkejte na úspěšné načtení dat ze STIS.';
    list.append(message);
    return;
  }
  filtered.forEach(match => list.append(createMatchRow(match)));
}

function renderRosters() {
  const list = $('#rosters');
  list.replaceChildren();
  const entries = Object.entries(state.rosters);
  const playersCount = entries.reduce((sum, [, players]) => sum + players.length, 0);
  $('#stat-players').textContent = playersCount.toLocaleString('cs-CZ');
  $('#roster-count').textContent = `${entries.length} družstev`;
  entries.sort(([a], [b]) => a.localeCompare(b, 'cs'));

  if (!entries.length) {
    const message = document.createElement('p');
    message.className = 'empty';
    message.textContent = 'Soupisky zatím nejsou k dispozici.';
    list.append(message);
    return;
  }

  entries.forEach(([team, players]) => {
    const card = document.createElement('article');
    card.className = 'roster-team';
    const heading = document.createElement('h3');
    heading.textContent = team;
    const ul = document.createElement('ul');
    players.forEach(player => {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.textContent = player.name || 'Neznámý hráč';
      const rating = document.createElement('span');
      rating.textContent = player.str ? `STR ${player.str}` : 'STR —';
      li.append(name, rating);
      ul.append(li);
    });
    card.append(heading, ul);
    list.append(card);
  });
}

function render() {
  const finished = state.matches.filter(match => match.isFinished).length;
  const upcoming = state.matches.filter(match => !match.isFinished && !match.isLive).length;
  $('#stat-matches').textContent = state.matches.length.toLocaleString('cs-CZ');
  $('#stat-finished').textContent = finished.toLocaleString('cs-CZ');
  $('#stat-upcoming').textContent = upcoming.toLocaleString('cs-CZ');
  renderMatches();
  renderRosters();
}

async function loadData() {
  $('#refresh').disabled = true;
  $('#updated-at').textContent = 'Načítám data…';
  try {
    const [, rosters, matches, , predictions] = await Promise.all(DATA_FILES.map(fetchJson));
    if (!Array.isArray(matches) || !rosters || typeof rosters !== 'object') {
      throw new Error('Data mají neplatný formát.');
    }
    state.matches = matches;
    state.rosters = rosters;
    state.predictions = predictions || {};
    const generatedAt = state.predictions.generatedAt;
    $('#updated-at').textContent = generatedAt
      ? `Predikce aktualizovány ${formatDate(generatedAt)}`
      : 'Data načtena';
    const notice = $('#notice');
    notice.hidden = state.matches.length > 0;
    notice.className = 'notice';
    notice.textContent = 'JSON soubory jsou dostupné, ale zatím neobsahují utkání. Automatický sběr dat musí nejprve úspěšně doběhnout.';
    render();
  } catch (error) {
    const notice = $('#notice');
    notice.hidden = false;
    notice.className = 'notice error';
    notice.textContent = `Data se nepodařilo načíst: ${error.message}. Zkuste Obnovit nebo to ověřte později.`;
    $('#updated-at').textContent = 'Chyba načítání';
  } finally {
    $('#refresh').disabled = false;
  }
}

document.querySelectorAll('.filter').forEach(button => {
  button.addEventListener('click', () => {
    state.filter = button.dataset.filter;
    document.querySelectorAll('.filter').forEach(item => item.classList.toggle('active', item === button));
    renderMatches();
  });
});
$('#search').addEventListener('input', event => {
  state.search = event.target.value.trim();
  renderMatches();
});
$('#refresh').addEventListener('click', loadData);
loadData();
