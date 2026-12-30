from rich.table import Table

from fal.api.client import SyncServerlessClient
from fal.volumes import canonical_volume_name

from .parser import FalClientParser


def _create(args):
    client = SyncServerlessClient(host=args.host, team=args.team)
    name = client.volumes.create(args.name)
    args.console.print(name)


def _delete(args):
    client = SyncServerlessClient(host=args.host, team=args.team)
    name = canonical_volume_name(args.name)
    client.volumes.delete(name)
    args.console.print(f"[green]Deleted volume '{name}'[/green]")


def _list(args):
    client = SyncServerlessClient(host=args.host, team=args.team)
    table = Table()
    table.add_column("Name", no_wrap=True)
    for name in client.volumes.list():
        table.add_row(name)
    args.console.print(table)


def _add_create_parser(subparsers, parents):
    create_help = "Create a volume and print its canonical name."
    parser = subparsers.add_parser(
        "create",
        description=create_help,
        help=create_help,
        parents=parents,
    )
    parser.add_argument(
        "name",
        help="Volume name (letters, digits, '.', '_', '-'; stored lowercase).",
    )
    parser.set_defaults(func=_create)


def add_parser(main_subparsers, parents):
    volumes_help = "Manage fal volumes."
    parser = main_subparsers.add_parser(
        "volumes",
        aliases=["volume"],
        parents=parents,
        description=volumes_help,
        help=volumes_help,
    )

    subparsers = parser.add_subparsers(
        title="Commands",
        metavar="command",
        required=True,
        parser_class=FalClientParser,
    )

    _add_create_parser(subparsers, parents)

    delete_help = (
        "Delete a volume. No app alias may point to a revision that mounts it."
    )
    delete_parser = subparsers.add_parser(
        "delete",
        description=delete_help,
        help=delete_help,
        parents=parents,
    )
    delete_parser.add_argument("name", help="Volume name (case-insensitive).")
    delete_parser.set_defaults(func=_delete)

    list_help = "List volume names."
    list_parser = subparsers.add_parser(
        "list",
        aliases=["ls"],
        description=list_help,
        help=list_help,
        parents=parents,
    )
    list_parser.set_defaults(func=_list)
