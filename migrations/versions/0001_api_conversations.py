"""Initial API conversation schema."""
from alembic import op
import sqlalchemy as sa

revision = '0001_api_conversations'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('api_conversations', sa.Column('id', sa.String(36), primary_key=True), sa.Column('owner', sa.String(255), nullable=False))
    op.create_index('ix_api_conversations_owner', 'api_conversations', ['owner'])
    op.create_table('api_messages', sa.Column('conversation_id', sa.String(36), sa.ForeignKey('api_conversations.id', ondelete='CASCADE'), primary_key=True), sa.Column('sequence', sa.Integer(), primary_key=True), sa.Column('role', sa.String(16), nullable=False), sa.Column('content', sa.Text(), nullable=False))


def downgrade():
    op.drop_table('api_messages')
    op.drop_index('ix_api_conversations_owner', table_name='api_conversations')
    op.drop_table('api_conversations')
