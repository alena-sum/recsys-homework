from collections import Counter
import ast
import csv
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd


FILES = ('user_ratings.gz', 'item_meta.gz')


def stable_key(*values):
    value = json.dumps(values, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(value.encode()).digest()


def prepare_files(folder, url, local_archive=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if all((folder / name).is_file() for name in FILES):
        return
    if local_archive is not None and Path(local_archive).is_file():
        extract_archive(Path(local_archive), folder)
        return
    parts = urlsplit(url)
    if parts.hostname in {'www.dropbox.com', 'dropbox.com'}:
        query = dict(parse_qsl(parts.query))
        query.update(dl='1')
        url = urlunsplit(parts._replace(query=urlencode(query)))
    archive = folder / 'download.part'
    try:
        subprocess.run(
            ['curl', '-fL', '--retry', '2', '--connect-timeout', '20',
             '--max-time', '1800', '-o', str(archive), url], check=True
        )
        extract_archive(archive, folder)
    finally:
        archive.unlink(missing_ok=True)


def extract_archive(archive, folder):
    try:
        source = tarfile.open(archive, 'r:*')
    except tarfile.ReadError as error:
        raise ValueError('Не удалось открыть архив Дзена.') from error
    with source:
        members = {Path(entry.name).name: entry for entry in source if entry.isfile()}
        if any(name not in members for name in FILES):
            raise ValueError('В архиве отсутствуют файлы оценок или метаданных.')
        for name in FILES:
            target = folder / name
            part = folder / f'{name}.part'
            try:
                with source.extractfile(members[name]) as inp, part.open('wb') as output:
                    shutil.copyfileobj(inp, output)
                with gzip.open(part, 'rb') as check:
                    if not check.read(1):
                        raise ValueError(f'Пустой файл: {name}')
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)


def read_rows(path):
    csv.field_size_limit(64 * 1024 * 1024)
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as source:
        yield from csv.DictReader(source)


def rating_dict(raw, audit=None):
    try:
        values = json.loads(raw.replace("'", '"'))
    except json.JSONDecodeError:
        values = ast.literal_eval(raw)
    if not isinstance(values, dict):
        raise ValueError('Ожидается словарь оценок.')
    ratings = {}
    for item, label in values.items():
        if isinstance(label, str) and label in ('0', '1'):
            label = int(label)
        if label in (0, 1):
            ratings[str(item)] = int(label)
        elif audit is not None:
            audit['ignored_ratings'] += 1
    return ratings


def split_history(user, events, seed):
    ordered = sorted(events, key=lambda item: stable_key(seed, user, item))
    n_history = int(0.6 * len(events))
    n_train = int(0.8 * len(events))
    parts = (ordered[:n_history], ordered[n_history:n_train], ordered[n_train:])
    if any(not part for part in parts) or not any(events[i] for i in parts[0]):
        return None
    return tuple({item: events[item] for item in part} for part in parts)


def load_data(folder, seed, max_users, max_items):
    stats = Counter()
    seen_items, user_ids = set(), set()
    distribution, history_lengths = Counter(), Counter()
    chosen = []
    ratings_path, metadata_path = (Path(folder) / name for name in FILES)
    for row in read_rows(ratings_path):
        user = row['userId']
        if not user or user in user_ids:
            raise ValueError(f'Не указан или повторяется ID пользователя: {user!r}')
        user_ids.add(user)
        train = rating_dict(row['trainRatings'], stats)
        seen_items.update(train)
        stats['raw_train_events'] += len(train)
        distribution.update(train.values())
        history_lengths[len(train)] += 1
        if len(train) >= 5 and any(train.values()):
            stats['eligible_before_sampling'] += 1
            key = -int.from_bytes(stable_key(seed, user), 'big')
            entry = (key, user, train)
            if len(chosen) < max_users:
                heapq.heappush(chosen, entry)
            elif key > chosen[0][0]:
                heapq.heapreplace(chosen, entry)

    selected = []
    for _, user, train in chosen:
        parts = split_history(user, train, seed)
        if parts is not None:
            selected.append((user, parts))
    counts = Counter(item for _, parts in selected for item in parts[0])
    items = sorted(counts, key=lambda item: (-counts[item], item))[:max_items]
    item_index = {item: index for index, item in enumerate(items)}
    users, histories, training, validation, known = [], [], [], [], []
    popularity = Counter()
    for user, parts in sorted(selected, key=lambda row: row[0]):
        history, train, valid = ({item_index[item]: label for item, label in part.items()
                                 if item in item_index} for part in parts)
        likes = [item for item, label in history.items() if label]
        if not likes:
            continue
        users.append(user)
        histories.append(history)
        training.append(train)
        validation.append(valid)
        popularity.update(likes)
        known.append(set().union(*parts))

    stats.update(raw_users=len(user_ids), raw_train_items=len(seen_items),
                 selected_users=len(chosen), users_with_valid_split=len(selected),
                 users=len(users), catalog_items=len(items),
                 history_events=sum(map(len, histories)), attraction_events=sum(map(len, training)),
                 validation_events=sum(map(len, validation)))
    if len(users) < 10 or len(items) < 5:
        raise ValueError('Мало пользователей или объектов после фильтрации.')
    metadata = {}
    for row in read_rows(metadata_path):
        item = row['itemId']
        if item in item_index:
            metadata[item] = ((row['title'] or '').strip(), (row['content'] or '').strip())
    meta = pd.DataFrame([metadata.get(item, ('', '')) for item in items],
                        columns=['title', 'body'])
    stats['catalog_with_text'] = int((meta.title.ne('') | meta.body.ne('')).sum())
    return dict(users=users, items=items, item_index=item_index, histories=histories,
                training=training, validation=validation, known=known, popularity=popularity,
                meta=meta, stats=stats, raw_labels=distribution, raw_lengths=history_lengths,
                ratings_path=ratings_path, raw_popularity=counts)


def final_targets(data):
    users = {user: i for i, user in enumerate(data['users'])}
    index = data['item_index']
    targets, audit, test_items = {}, Counter(), set()
    for row in read_rows(data['ratings_path']):
        test = rating_dict(row['testRatings'])
        test_items.update(test)
        audit['raw_test_events'] += len(test)
        positives = {item for item, label in test.items() if label == 1}
        audit['test_positives'] += len(positives)
        user = row['userId']
        if user not in users:
            audit['excluded_by_user'] += len(positives)
            continue
        i = users[user]
        audit['retained_test_events'] += len(test)
        audit['outside_catalog'] += len(positives - index.keys())
        in_catalog = positives & index.keys()
        audit['seen_in_train'] += len(in_catalog & data['known'][i])
        allowed = {index[item] for item in in_catalog - data['known'][i]}
        if allowed:
            targets[i] = allowed
        else:
            audit['users_without_target'] += 1
    audit.update(raw_test_items=len(test_items), test_users=len(targets),
                 excluded_users=data['stats']['raw_users'] - len(targets),
                 allowed_targets=sum(map(len, targets.values())))
    assert audit['test_positives'] == sum(audit[k] for k in (
        'excluded_by_user', 'outside_catalog', 'seen_in_train', 'allowed_targets'))
    return targets, audit
