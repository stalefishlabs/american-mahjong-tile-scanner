# Where the trainer reads its inputs and writes its outputs. Every script imports DATA and OUT from here.
#   TILE_DATA  the data folder (default: trainer/data). Nothing in it goes in git; get_data.md says how to fill it.
#   TILE_OUT   where trained weights and exported models go (default: <TILE_DATA>/weights)
import os
HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.abspath(os.environ.get('TILE_DATA') or os.path.join(HERE,'data'))
OUT=os.path.abspath(os.environ.get('TILE_OUT') or os.path.join(DATA,'weights'))
