// Writes the redirect pages. Run once: node build.mjs
import { mkdirSync, writeFileSync } from 'node:fs';

const NEW = 'https://rfetha.com';
const pages = {
	'/': '/',
	'/about/': '/',
	'/en/': '/',
	'/en/about/': '/',
	'/tr/': '/',
	'/tr/about/': '/',
	'/blog/': '/blog/',
	'/en/blog/': '/blog/',
	'/tr/blog/': '/blog/',
	'/blog/why-decoder-only/': '/blog/why-decoder-only/',
	'/en/blog/why-decoder-only/': '/blog/why-decoder-only/',
	'/tr/blog/why-decoder-only/': '/blog/why-decoder-only/',
	'/blog/how-a-language-model-is-made/': '/blog/how-a-language-model-is-made/',
	'/portfolio/': '/portfolio/',
};

// Why: the script keeps a #section of the old link; the refresh works without it
// and is what search engines read as a permanent redirect.
const page = (url) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to rfetha.com</title>
<link rel="canonical" href="${url}">
<script>location.replace(${JSON.stringify(url)} + location.hash)</script>
<meta http-equiv="refresh" content="0; url=${url}">
</head>
<body><p>This page moved to <a href="${url}">${url}</a>.</p></body>
</html>
`;

for (const [from, to] of Object.entries(pages)) {
	mkdirSync(`.${from}`, { recursive: true });
	writeFileSync(`.${from}index.html`, page(NEW + to));
}

writeFileSync(
	'404.html',
	`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to rfetha.com</title>
<script>location.replace('${NEW}' + location.pathname + location.search + location.hash)</script>
</head>
<body><p>This site moved to <a href="${NEW}/">${NEW}</a>.</p></body>
</html>
`,
);

const feed = await (await fetch(`${NEW}/rss.xml`)).text();
if (!feed.includes('<item>')) throw new Error('no items in the feed');
const moved = `<item><title>This feed moved to rfetha.com</title><link>${NEW}/rss.xml</link><guid isPermaLink="false">feed-moved-to-rfetha-com</guid><description>New posts appear only at ${NEW}/rss.xml. Please subscribe to that address.</description><pubDate>Sat, 26 Dec 2026 15:00:00 GMT</pubDate></item>`;
const out = feed.replace('<item>', () => moved + '<item>');
writeFileSync('rss.xml', out);
writeFileSync('en/rss.xml', out);
