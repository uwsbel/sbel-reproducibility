"""Command line: bin/chrono-agentic {run,check,advise,verify,status}.

    run A marble rolls along a flat table.         one request, end to end
    run "A marble rolls along a flat table." --name marble
    check DIR                                      spec, static check and smoke run (the builder's ./check)
    verify history/RUN/iteration_NNN               re-hash an accepted iteration
    status history/RUN                             print run.json
"""
import argparse
import json
import re
import sys
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from infra import controller, runtime
from infra.orchestrator import Config, Run


def request_and_name(value, name=None):
    path = Path(value)
    if path.is_file():
        text, stem = path.read_text(), path.stem
    else:
        text, stem = value, re.sub(r'[^a-z0-9]+', '_', value.lower())[:48].strip('_')
    return text, name or f'{stem}_{datetime.now():%Y%m%d_%H%M%S}'


def main():
    parser = argparse.ArgumentParser(prog='chrono-agentic', description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    running = sub.add_parser('run')
    running.add_argument('request', nargs='+', help='request text (quoted or not) or a prompt file')
    running.add_argument('--name')
    for field in fields(Config):
        kind = type(field.default)
        parse = (lambda v: v.lower() in ('1', 'true', 'yes')) if kind is bool else kind
        running.add_argument('--' + field.name.replace('_', '-'), dest=field.name, type=parse)
    checking = sub.add_parser('check')
    checking.add_argument('directory')
    checking.add_argument('--profile')
    advising = sub.add_parser('advise')
    advising.add_argument('directory')
    advising.add_argument('what', choices=('bounce', 'roll', 'slide'))
    advising.add_argument('numbers', nargs='*', type=float)
    sub.add_parser('verify').add_argument('iteration')
    sub.add_parser('status').add_argument('run')
    args = parser.parse_args()

    sys.exit(COMMANDS[args.command](args))


def run(args):
    request, name = request_and_name(' '.join(args.request), args.name)
    config = Config(**{f.name: getattr(args, f.name) for f in fields(Config)
                       if getattr(args, f.name) is not None})
    run_dir = runtime.ROOT / 'history' / name
    status = Run(request, run_dir, config).execute()
    print(json.dumps({'run': str(run_dir), 'status': status}))
    return 0 if status == 'accepted' else 1


def check(args):
    try:
        left = controller.take_check(args.directory)
    except controller.ControllerError as exc:
        print(exc)
        return 1
    found = controller.preflight(args.directory, args.profile or runtime.output_profile(),
                                 runtime.ROOT / 'history' / Path(args.directory).name)
    for item in found:
        print(f'- {item["check"]} [{item["target"]}]: {item["detail"]}')
    for image in sorted(Path(args.directory).glob(f'{controller.PREVIEW}/*.png')):
        print(f'first frame of camera {image.stem}: {controller.PREVIEW}/{image.name} (read it now)')
    print('check passed' if not found else f'{len(found)} problem(s)')
    if left is not None:
        print(f'./check runs left before the next launch: {left}')
    return 1 if found else 0


def verify(args):
    problems = controller.verify(Path(args.iteration))
    print(json.dumps(problems))
    return 1 if problems else 0


def status(args):
    print((Path(args.run) / 'run.json').read_text())
    return 0


def advise(args):
    from infra import advise as tables
    print(tables.answer(args.directory, args.what, args.numbers))
    return 0


COMMANDS = {'run': run, 'check': check, 'advise': advise, 'verify': verify, 'status': status}


if __name__ == '__main__':
    main()
