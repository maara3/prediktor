const fs = require('fs');
const puppeteer = require('puppeteer');

const BASE_URL = process.env.STIS_BASE_URL || 'https://stis.ping-pong.cz';
const SVAZY = ['420107', '420707', '420710', '420712', '420810'];
const SEASONS = [2022, 2023, 2024, 2025, 2026];
const YOUTH_RE = /(žák|dorost|mládež)/i;

function readJson(path, fallback) {
  if (!fs.existsSync(path)) return fallback;
  return JSON.parse(fs.readFileSync(path, 'utf8'));
}

function safeName(value) {
  return String(value || '').replace(/\s+/g, ' ').trim();
}

function playerUid(name, clubName, season) {
  const crypto = require('crypto');
  return crypto.createHash('sha1').update(`${clubName}|${season}|${name}`).digest('hex');
}

function parseScore(text) {
  const match = String(text || '').match(/(\d+)\s*:\s*(\d+)/);
  return match ? `${match[1]}:${match[2]}` : '';
}

function requireHtmlPageResponse(response, url) {
  if (!response || response.status() !== 200) {
    throw new Error(`STIS returned HTTP ${response?.status() ?? 'no response'} for ${url}`);
  }
}

async function scrape() {
  const clubs = readJson('clubs.json', []);
  const rosters = readJson('rosters.json', {});
  const matches = readJson('matches.json', []);
  const details = readJson('details.json', {});
  const scrapedMatchIds = new Set();
  const browser = await puppeteer.launch({
    headless: 'new',
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']
  });
  const page = await browser.newPage();
  await page.setRequestInterception(true);
  page.on('request', request => {
    const type = request.resourceType();
    if (['image', 'stylesheet', 'font', 'media'].includes(type)) request.abort();
    else request.continue();
  });

  for (const svazId of SVAZY) {
    for (const season of SEASONS) {
      const rosterUrl = `${BASE_URL}/soupisky/svaz-${svazId}/rocnik-${season}/`;
      try {
        const response = await page.goto(rosterUrl, { waitUntil: 'domcontentloaded', timeout: 45000 });
        requireHtmlPageResponse(response, rosterUrl);
        const rosterPage = await page.evaluate(({ svazId, season, youthReSource }) => {
          const youthRe = new RegExp(youthReSource, 'i');
          const out = [];
          document.querySelectorAll('a[href*="/soutez-"], a[href*="soutez"]').forEach(a => {
            const competitionName = (a.closest('tr')?.innerText || a.innerText || '').replace(/\s+/g, ' ').trim();
            if (!youthRe.test(competitionName)) out.push({ competitionUrl: a.href, name: competitionName });
          });
          document.querySelectorAll('tr').forEach((tr, rowIndex) => {
            const text = tr.innerText.replace(/\s+/g, ' ').trim();
            if (!text) return;
            const teamMatch = text.match(/(ST|SK|TJ|OS|RS)[A-Za-zÀ-ž .'-]+(?: [A-D])\b/);
            const links = [...tr.querySelectorAll('a')].map(a => a.href);
            if (links.length === 0) return;
            const cells = [...tr.querySelectorAll('td')].map(td => td.innerText.replace(/\s+/g, ' ').trim());
            out.push({ rowIndex, text, cells, teamName: teamMatch?.[0] || '', teamLinks: links });
          });
          return { svazId, season, out };
        }, { svazId, season, youthReSource: YOUTH_RE.source });

        // Link-driven STIS pages vary in markup. Preserve this deterministic fallback
        // so arbitrary table markup can still yield team and player text.
        for (const row of rosterPage.out) {
          if (!row.teamLinks || !row.text) continue;
          const teamName = safeName(row.teamName || row.cells.find(cell => /^[^\d]{3,}\b[A-D]$/.test(cell)) || '');
          if (!teamName) continue;
          if (!rosters[teamName]) rosters[teamName] = [];
          const parts = (row.cells || []).map(safeName).filter(Boolean);
          if (parts.length < 2) continue;
          const name = parts[1] || parts[0];
          const birthMatch = row.text.match(/\b(19\d{2}|20\d{2})\b/);
          const strMatch = row.text.match(/\b(\d{3,5})\b/g);
          const str = strMatch ? Number(strMatch[strMatch.length - 1]) : 0;
          rosters[teamName].push({
            playerUid: uidFromNode(name, teamName, season),
            name,
            svazId,
            season,
            birthYear: birthMatch ? Number(birthMatch[1]) : null,
            age: birthMatch ? season - Number(birthMatch[1]) : null,
            str,
            hasStr: str > 0 ? 1 : 0,
            order: rosters[teamName].length + 1
          });
        }
      } catch (error) {
        await browser.close();
        throw new Error(`Roster scrape failed for ${svazId}/${season}: ${error.message}`, { cause: error });
      }

      const scheduleUrl = `${BASE_URL}/los-vse/svaz-${svazId}/rocnik-${season}/`;
      try {
        const response = await page.goto(scheduleUrl, { waitUntil: 'domcontentloaded', timeout: 45000 });
        requireHtmlPageResponse(response, scheduleUrl);
        const scheduleRows = await page.evaluate(() => [...document.querySelectorAll('tr')].map(tr => ({
          text: tr.innerText.replace(/\s+/g, ' ').trim(),
          href: tr.querySelector('a[href*="/utkani-"]')?.href || '',
          html: tr.innerHTML
        })).filter(row => row.href));

        for (const row of scheduleRows) {
          const idMatch = row.href.match(/utkani-(\d+)/);
          if (!idMatch) continue;
          const matchId = idMatch[1];
          scrapedMatchIds.add(matchId);
          const isWalkover = /(?:\bWO\b|kontum)/i.test(row.text);
          const dateMatch = row.text.match(/(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{4})\s*(\d{1,2}:\d{2})?/);
          const teams = [...row.text.matchAll(/([A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][A-Za-zÁ-ž0-9 .'-]+(?: [A-D]))/g)]
            .map(match => match[1].trim()).filter(Boolean);
          const score = parseScore(row.text);
          const existing = matches.find(match => match.id === matchId);
          if (!existing) {
            matches.push({
              id: matchId,
              svazId,
              soutezId: (row.href.match(/soutez-(\d+)/) || [,''])[1],
              season,
              playedAt: dateMatch ? normalizeDate(dateMatch[1], dateMatch[2]) : null,
              home: teams[0] || '',
              away: teams[1] || '',
              score,
              isFinished: score !== '' || isWalkover,
              isLive: false,
              isWalkover
            });
          }

          const match = matches.find(item => item.id === matchId);
          if (!match || (!match.isFinished && details[matchId])) continue;
          if (match.isFinished && details[matchId]) continue;
          if (match.isWalkover) continue;

          const detailResponse = await page.goto(row.href, { waitUntil: 'domcontentloaded', timeout: 45000 });
          requireHtmlPageResponse(detailResponse, row.href);
          const extracted = await page.evaluate(() => [...document.querySelectorAll('tr')].map((tr, index) => {
            const text = tr.innerText.replace(/\s+/g, ' ').trim();
            const setMatch = text.match(/(\d+)\s*:\s*(\d+)/);
            const names = [...tr.querySelectorAll('td')].map(td => td.innerText.replace(/\s+/g, ' ').trim());
            const balls = [...tr.querySelectorAll('.ball, [class*="bod"], [data-balls]')]
              .map(el => Number(el.getAttribute('data-balls') || el.innerText)).filter(Number.isFinite);
            return { order: index + 1, text, names, setMatch, balls };
          }));
          details[matchId] = extracted.filter(row => row.setMatch && row.names.length >= 2).map((row, index) => ({
            order: index + 1,
            isDoubles: index < 2,
            home: row.names[0] || '',
            away: row.names[1] || '',
            balls: row.balls,
            setsFinal: `${row.setMatch[1]}:${row.setMatch[2]}`,
            matchScore: ''
          }));
        }
      } catch (error) {
        await browser.close();
        throw new Error(`Schedule scrape failed for ${svazId}/${season}: ${error.message}`, { cause: error });
      }
    }
  }

  await browser.close();
  if (!scrapedMatchIds.size) {
    throw new Error('STIS pages contained no match links; keeping existing JSON files unchanged.');
  }
  // Build the team-to-club hierarchy incrementally from the schedule roster.
  // This remains deterministic and deduplicates team names across the 5 swazs.
  const clubsByKey = new Map();
  for (const match of matches) {
    for (const teamName of [match.home, match.away]) {
      if (!teamName) continue;
      const clubName = teamName.replace(/\s+[A-D]$/, '').trim();
      const key = `${clubName}|${match.svazId}`;
      if (!clubsByKey.has(key)) clubsByKey.set(key, {
        clubName,
        svazId: match.svazId,
        teams: []
      });
      if (!clubsByKey.get(key).teams.includes(teamName)) {
        clubsByKey.get(key).teams.push(teamName);
      }
    }
  }
  clubs.splice(0, clubs.length, ...clubsByKey.values());
  fs.writeFileSync('clubs.json', JSON.stringify(clubs, null, 2));
  fs.writeFileSync('rosters.json', JSON.stringify(rosters, null, 2));
  fs.writeFileSync('matches.json', JSON.stringify(matches, null, 2));
  fs.writeFileSync('details.json', JSON.stringify(details, null, 2));
  console.log(`Updated: ${matches.length} matches, ${Object.keys(details).length} match detail records`);
}

function uidFromNode(name, clubName, season) {
  const crypto = require('crypto');
  return crypto.createHash('sha1').update(`${clubName}|${season}|${name}`).digest('hex');
}

function normalizeDate(date, time) {
  const parts = date.match(/(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})/);
  if (!parts) return null;
  return `${parts[3]}-${parts[2].padStart(2, '0')}-${parts[1].padStart(2, '0')}T${(time || '12:00').padStart(5, '0')}:00`;
}

if (require.main === module) {
  scrape().catch(error => {
    console.error(error);
    process.exit(1);
  });
}

module.exports = {
  SVAZY,
  SEASONS,
  YOUTH_RE,
  normalizeDate,
  parseScore,
  requireHtmlPageResponse,
  scrape
};
